// Compound warm start (STE-3343 WC-10, 2026-12-04): with the default policies (reuseContacts and matchNearest on), a
// compound child pair against a body warm-starts as the contacts module's pairs do (emitStaged's compound variant,
// ../src/avbd3d/gpu/wgsl-geometry.ts): it keeps a resting pair's last manifold, scales nearest matching by the smaller
// of both bodies' smallest sides, and has no lone-contact rule. A one-part compound (box, sphere, capsule, hull) is
// checked against the native body of its shape, set down at rest and landing at 3 m/s, over 5 s, on a box floor, on a
// dynamic slab lying on it (a compound against a dynamic body), on a bumpy mesh and on the same heightfield:
//   - on the mesh and the heightfield (whose pairs neither path reuses) its path is the body's (1e-6 m; measured 0);
//   - on the floor and the slab it is within 1 mm of the body's, or within twice the body's own spread when the body
//     is set down 1 µm aside, whichever is more. Exact parity is not reachable there: the reused contact's C(x-) is
//     computed by emitStaged where the native pair's is computed by the contacts module's copyContacts, the same
//     expression in another shader module, and the two differ in f32 round-off (on Metal, 5e-11 m in a tangent row on
//     the first reuse); a pair's reuse is decided by a tolerance on the bodies' moves, which that round-off can tip.
// Bounds: the first stated (contacts 1e-5 m, paths 1e-4 m, with a sphere and a box dropped onto the part) failed: that
// scene's native body itself moved 62 cm when set down 1 µm aside. These were set after measuring the scenes below,
// on this branch and on main (main fails the second: 18 mm for a capsule landing on the slab). M4 Max only
// (docs/FINDINGS.md "Compound warm start").

import assert from 'node:assert/strict';
import { convexHull, type HullShape } from '../src/avbd3d/hull.ts';
import { type Body, type CompoundPart, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { axisAngle } from '../tests/helpers/compounds.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** A rock in its principal frame (as tests-gpu/compound-hulls.gpu.test.ts: a hull body and its one-part compound then share their pose to the bit). */
function rock(seed: number): HullShape {
  const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
  const points: number[] = [];
  for (let k = 0; k < 14; k++) {
    const u = 2 * rand() - 1;
    const t = 2 * Math.PI * rand();
    const r = Math.sqrt(1 - u * u);
    points.push(0.3 * r * Math.cos(t), 0.2 * u, 0.25 * r * Math.sin(t));
  }
  return { ...convexHull(points)!, center: [0, 0, 0], rotation: [0, 0, 0, 1] };
}

/** The surface: gentle hills, y up (as tests-gpu/compound-mesh.gpu.test.ts). */
const height = (x: number, z: number) => 0.35 * Math.sin(x / 1.7) * Math.cos(z / 2.3) + 0.05 * Math.sin(3.1 * x + 1.3 * z);
const CELLS = 40;
const CELL = 0.5;
type Ground = 'floor' | 'slab' | 'mesh' | 'heightfield';

/** The ground; on 'slab', a dynamic 1.2 × 0.1 × 1.2 box lying on the floor under the part (returned for the paths). */
function addGround(world: World, kind: Ground): Body | null {
  if (kind === 'mesh') world.addStaticMesh(gridMesh(CELLS, CELLS, CELL, height, true), { friction: 0.6 });
  else if (kind === 'heightfield') {
    const n = CELLS + 1;
    const heights = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) heights[i * n + j] = height((j - CELLS / 2) * CELL, (i - CELLS / 2) * CELL);
    world.addHeightfield({ heights, rows: n, columns: n, size: [CELLS * CELL, CELLS * CELL], friction: 0.6 });
  } else world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true, friction: 0.6 });
  return kind === 'slab' ? world.addBox({ size: [1.2, 0.1, 1.2], density: 300, friction: 0.5, position: [1.3, 0.05, -0.7], velocity: [0, 0, 0] })! : null;
}

type Pose = { position: Vec3; rotation: Quat; velocity: Vec3 };
const hull = rock(7);
const SHAPES: [string, CompoundPart, (w: World, o: Pose) => Body][] = [
  ['box', { shape: 'box', size: [0.4, 0.25, 0.3] }, (w, o) => w.addBox({ size: [0.4, 0.25, 0.3], density: 300, friction: 0.5, ...o })!],
  ['sphere', { shape: 'sphere', radius: 0.2 }, (w, o) => w.addSphere({ radius: 0.2, density: 300, friction: 0.5, ...o })!],
  ['capsule', { shape: 'capsule', radius: 0.125, halfLength: 0.25 }, (w, o) => w.addCapsule({ radius: 0.125, halfLength: 0.25, density: 300, friction: 0.5, ...o })!],
  ['hull', { shape: 'hull', hull }, (w, o) => w.addHull({ shape: hull, density: 300, friction: 0.5, ...o })!],
];

gpuTest('with the default warm-start policies, a one-part compound follows the native body of its shape: box, sphere, capsule and hull parts, at rest and landing at 3 m/s, on a floor, a slab, a mesh and a heightfield', async (device) => {
  const report: string[] = [];
  const tilt = axisAngle([0.3, 0.2, 0.93], 0.6) as Quat;
  for (const ground of ['floor', 'slab', 'mesh', 'heightfield'] as const) {
    for (const [name, part, plain] of SHAPES) {
      for (const landing of [false, true]) {
        const where = `${ground} ${name} ${landing ? 'landing at 3 m/s' : 'at rest'}`;
        // The native body, the native body set down 1 µm aside, the compound. A hull part has no hull vertex contacts
        // (on by default since STE-3702), so its twin is the native hull without them, as in compound-hulls.gpu.test.ts
        const worlds = await Promise.all([0, 1, 2].map(() => World.create({ device, maxBodies: 4, ...(name === 'hull' ? { hullVertexContacts: false } : {}) })));
        try {
          if (name === 'hull') assert.ok(worlds[0].hullsEnabled, 'the native twin needs hulls as hulls');
          for (const w of worlds) assert.ok(w.solver.params.reuseContacts && w.solver.params.matchNearest, 'the defaults');
          const slabs = worlds.map((w) => addGround(w, ground));
          const lift = ground === 'slab' ? 0.1 : 0;
          const at = (x: number, y: number, z: number): Vec3 => [x, y + lift + (ground === 'mesh' || ground === 'heightfield' ? height(x, z) : 0), z];
          // At rest: level, about 5 mm above the ground (the capsule, along its local y, on its side); landing: 0.6 m up,
          // tilted, at 3 m/s down
          const rest = name === 'sphere' || name === 'hull' ? 0.205 : 0.13;
          const pose: Pose = landing
            ? { position: at(1.3, 0.6, -0.7), rotation: name === 'sphere' ? [0, 0, 0, 1] : tilt, velocity: [0.5, -3, 0.3] }
            : { position: at(1.3, rest, -0.7), rotation: name === 'capsule' ? axisAngle([0, 0, 1], Math.PI / 2) as Quat : [0, 0, 0, 1], velocity: [0, 0, 0] };
          const bodies = [
            plain(worlds[0], pose),
            plain(worlds[1], { ...pose, position: [pose.position[0] + 1e-6, pose.position[1], pose.position[2]] }),
            worlds[2].addCompound({ parts: [part], density: 300, friction: 0.5, ...pose })!,
          ];
          assert.equal(bodies[2].index, bodies[0].index, 'the same slots');
          let twin = 0;
          let self = 0;
          for (let step = 0; step < 300; step++) {
            worlds.forEach((w) => w.step());
            if (step % 10 === 9) {
              await Promise.all(worlds.map((w) => w.read()));
              twin = Math.max(twin, dist(bodies[0].position, bodies[2].position));
              self = Math.max(self, dist(bodies[0].position, bodies[1].position));
              if (slabs[0]) {
                twin = Math.max(twin, dist(slabs[0].position, slabs[2]!.position));
                self = Math.max(self, dist(slabs[0].position, slabs[1]!.position));
              }
            }
          }
          const bound = ground === 'mesh' || ground === 'heightfield' ? 1e-6 : Math.max(1e-3, 2 * self);
          report.push(`${where}: ${twin.toExponential(2)} m from the native body over 5 s (set down 1 µm aside, the body moves ${self.toExponential(2)} m; bound ${bound.toExponential(1)})`);
          assert.ok(twin < bound, `${where}: ${twin} m from the native body (its own spread ${self})`);
        } finally {
          worlds.forEach((w) => w.destroy());
        }
      }
    }
  }
  console.log(report.join('\n'));
});
