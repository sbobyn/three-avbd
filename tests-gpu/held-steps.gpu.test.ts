// Held steps while storage grows in geometry Worlds (STE-3699). A World with static meshes or heightfields stages
// its geometry manifolds in a buffer that started at 1,024 and grew only from counters readbacks; a pour landing on
// the geometry overflowed it, and a loop that did not yield held every step until the next readback landed (118 to
// 371 held steps in the scale cases). The solver now keeps the staging buffer at STAGING_PER_BODY a body slot and
// particle in use, and manifold storage beside it, before encoding each step (solver.ts fitStaging).
//
// Each scene runs here in the loop that holds most: 100 steps between yields (as the scale tests run). Bounds stated
// before measuring: at most 10 held steps a scene, none lost (a non-finite pose, or through the geometry by more
// than 0.1 m at any read); the deepest penetration at the reads is reported (docs/FINDINGS.md "Held steps").

import assert from 'node:assert/strict';
import { buildTerrain, terrainHeights, terrainLayout, worldOptions } from '../examples/terrain-scene.ts';
import { heightfieldCorners, prepareHeightfield, type Heightfield } from '../src/queries/heightfield.ts';
import { type Body, type Quat, World } from '../src/lib/index.ts';
import { random, roomMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

const BATCH = 100;
const axisAngle = (a: number[], t: number): Quat => {
  const l = Math.hypot(a[0], a[1], a[2]) || 1, s = Math.sin(t / 2) / l;
  return [a[0] * s, a[1] * s, a[2] * s, Math.cos(t / 2)];
};
const hills = (x: number, z: number) => 2 * Math.sin(x / 9) * Math.cos(z / 13) + 0.3 * Math.sin(x / 1.7 + z / 2.3);

/** World y of the ground under (x, z) (a heightfield at the origin, unturned), or null off the grid. */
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

/** How far below the ground a body's lowest point is (vertical: 9 points along a capsule's segment, less its radius). */
function belowGround(hf: Heightfield, b: Body): number {
  const r = b.size[0] / 2;
  const half = b.shape === 'capsule' ? Math.max(b.size[1] / 2 - r, 0) : 0;
  const q = b.rotation, p = b.position;
  // The body's local +y turned by q
  const u = [2 * (q[0] * q[1] - q[3] * q[2]), 1 - 2 * (q[0] * q[0] + q[2] * q[2]), 2 * (q[1] * q[2] + q[3] * q[0])];
  let worst = -Infinity;
  for (let i = 0; i <= 8; i++) {
    const s = half * (i / 4 - 1);
    const x = p[0] + u[0] * s, y = p[1] + u[1] * s, z = p[2] + u[2] * s;
    const g = groundY(hf, x, z);
    if (g !== null) worst = Math.max(worst, g - (y - r));
  }
  return worst;
}

interface Scene { world: World; bodies: Body[]; lost: (b: Body) => boolean; depth: (b: Body) => number }

async function run(name: string, make: () => Promise<Scene>, steps: number) {
  const { world, bodies, lost, depth } = await make();
  try {
    const gone = new Set<Body>();
    let deepest = 0;
    for (let k = 0; k < steps; k += BATCH) {
      for (let s = 0; s < BATCH; s++) world.step();
      await world.read();
      for (const b of bodies) {
        if (![...b.position, ...b.rotation].every(Number.isFinite) || lost(b)) gone.add(b);
        else deepest = Math.max(deepest, depth(b));
      }
    }
    const { heldSteps, overflowSteps } = await world.readContactStorage();
    // The staging buffer's capacity is internal (solver storage): read for the log only
    const staging = (world.solver as unknown as { storage: { stagingCapacity: number } }).storage.stagingCapacity;
    const solver = world.solver;
    console.log(`held steps, ${name}: ${heldSteps} held of ${overflowSteps} overflowing in ${steps} steps (${BATCH} between yields), lost ${gone.size}, deepest ${(100 * deepest).toFixed(2)} cm at the reads; staging ${staging} manifolds (${((staging * 288) / 2 ** 20).toFixed(2)} MiB), manifold storage ${solver.manifoldCapacity}`);
    return { held: heldSteps ?? 0, lost: gone.size };
  } finally {
    world.destroy();
  }
}

gpuTest('held steps: geometry pours hold at most 10 steps while storage grows, in a loop that yields every 100 steps', async (device) => {
  const results: [string, { held: number; lost: number }][] = [];
  // WC-5's capsule pour into a closed room of 10,800 triangles (tests-gpu/capsule-mesh.gpu.test.ts)
  results.push(['room', await run('4,096 capsules into a mesh room', async () => {
    const N = 4096, half = 4, r = 0.08;
    const world = await World.create({ device, maxBodies: N + 8 });
    world.addStaticMesh(roomMesh([2 * half, 2 * half, 2 * half], 30), { friction: 0.4 });
    const rand = random(31);
    const bodies: Body[] = [];
    for (let k = 0; k < N; k++) {
      const i = k % 16, j = Math.floor(k / 16) % 16, l = Math.floor(k / 256);
      bodies.push(world.addCapsule({ radius: r, halfLength: 0.1, position: [-1.9 + 0.25 * i + 0.02 * rand(), -1.9 + 0.36 * l, -1.9 + 0.25 * j + 0.02 * rand()], rotation: axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand()), velocity: [3 * (rand() - 0.5), -2, 3 * (rand() - 0.5)], friction: 0.4 })!);
    }
    // Past a wall plane: the centre's farthest coordinate less the half-width, plus the radius
    const out = (b: Body) => Math.max(...b.position.map(Math.abs)) - half;
    return { world, bodies, lost: (b) => out(b) > Math.min(r, 0.1), depth: (b) => out(b) + r };
  }, 600)]);
  // The 513² heightfield scale cases (tests-gpu/heightfield.gpu.test.ts, heightfield-capsule.gpu.test.ts)
  for (const shape of ['sphere', 'capsule'] as const) {
    results.push([shape, await run(`4,096 ${shape}s on a 513² heightfield`, async () => {
      const N = 4096, rows = 513, columns = 513, size: [number, number] = [256, 256];
      const heights = Array.from({ length: rows * columns }, (_, s) => hills((s % columns / (columns - 1) - 0.5) * size[0], (Math.floor(s / columns) / (rows - 1) - 0.5) * size[1]));
      const hf = prepareHeightfield({ heights, rows, columns, size });
      const world = await World.create({ device, maxBodies: N + 4 });
      world.addHeightfield({ heights, rows, columns, size, friction: 0.5 });
      const rand = random(shape === 'sphere' ? 31 : 37);
      const bodies: Body[] = [];
      for (let k = 0; k < N; k++) {
        const x = -120 + 240 * ((k % 64) + 0.5 * rand()) / 64, z = -120 + 240 * (Math.floor(k / 64) + 0.5 * rand()) / 64;
        const position: [number, number, number] = [x, groundY(hf, x, z)! + 1 + rand(), z];
        if (shape === 'sphere') bodies.push(world.addSphere({ radius: 0.25, position, velocity: [rand() - 0.5, 0, rand() - 0.5], friction: 0.5 })!);
        else bodies.push(world.addCapsule({ radius: 0.2, halfLength: 0.3, position, rotation: axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand()), velocity: [rand() - 0.5, 0, rand() - 0.5], friction: 0.5 })!);
      }
      const centreBelow = (b: Body) => (groundY(hf, b.position[0], b.position[2]) ?? -Infinity) - b.position[1];
      return { world, bodies, lost: (b) => centreBelow(b) > 0.1, depth: (b) => belowGround(hf, b) };
    }, 600)]);
  }
  // The terrain page's scene at its start and its largest count (tests-gpu/terrain.gpu.test.ts)
  const heights = terrainHeights();
  for (const [count, steps] of [[4_000, 600], [64_000, 300]] as const) {
    results.push([`terrain ${count}`, await run(`terrain page, ${count.toLocaleString('en-US')} bodies`, async () => {
      const world = await World.create({ device, ...worldOptions(terrainLayout(count)) });
      const scene = buildTerrain(world, count, heights);
      scene.fill();
      const hf = scene.terrain.heightfield!.heightfield;
      const centreBelow = (b: Body) => (groundY(hf, b.position[0], b.position[2]) ?? Infinity) - b.position[1];
      return { world, bodies: scene.pile, lost: (b) => centreBelow(b) > 0.1, depth: (b) => belowGround(hf, b) };
    }, steps)]);
  }
  for (const [name, r] of results) {
    assert.equal(r.lost, 0, `${name}: lost`);
    assert.ok(r.held <= 10, `${name}: ${r.held} held steps`);
  }
});
