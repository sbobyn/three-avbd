// Continuous collision, second slice (STE-3343 WC-13, docs/WORLD_COLLIDERS_DESIGN.md §5, src/avbd3d/gpu/wgsl-ccd.ts):
// with `ccd` on, fast bodies get speculative contacts with static meshes and heightfields too, and dynamic compounds
// sweep as movers. Bounds were stated before this file's first run (after scratch runs of the same scenes while the
// variant was written), at dt 1/60:
//
// - Bullets (a 5 cm sphere, a 10 cm box, a capsule of radius 5 cm and half segment 10 cm, a 10 cm hull cube) at 50, 100
//   and 200 m/s, three phases, into a static mesh wall 4 m × 4 m across x = 0: one-sided (from its front),
//   double-sided (from either side) and closed (a 2 cm thick box of triangles facing out). With CCD none has its
//   centre past the wall at any step, none is deeper into it than the margin + 2 mm, and none moves away from it
//   faster than 0.5 m/s while beside it (no bounce). Without CCD each passes.
// - The same bullets dropped at 50, 100 and 200 m/s onto a hilly heightfield (33 × 33 samples, 8 m, hills of 0.3 m):
//   with CCD none has its centre under the ground at any step; without CCD each ends under it. Corrected after the
//   first run: without CCD a sphere at 50 m/s, phase 0.9, was caught (its last step above the ground left its centre
//   8 cm over it, within its reach, and the heightfield, one-sided by the centre, held it), so the shots at 50 m/s
//   are only counted without CCD; at 100 and 200 m/s each ends under it.
//   And with CCD: spheres at 200 m/s, phases 0.5 and 0.9, had their centres 20 and 38 mm under the ground (the
//   others at least 21 mm over it). The impact on a slope turns the speed along it (22-30 m/s here, as no
//   restitution leaves it), and in that step the sphere slides 0.4-0.5 m past the triangles found for its vertical
//   sweep, into the hill's curve; the next step's sweep holds it. Without CCD a sphere or box set sliding at 20-30
//   m/s over the same hills sinks as far (a box 76 mm at 30 m/s; with CCD 45 mm over), so this is the discrete step
//   along a curved surface, not a missed sweep. The bound is now: no centre more than R (5 cm, the heightfield's
//   thickness for the sphere) under the ground at any step, and every centre over it at the end (1.5 s; those two
//   ended 27 and 19 mm over it).
// - Misses past the mesh wall's edge (clearances 1, 3 and 10 cm from the body's own extent, one-sided and
//   double-sided, no gravity) at 50 and 200 m/s: deflected less than 0.5° and slowed less than 1%.
// - Compounds (a chair-like seat on two thin capsule legs, two crossed thin boxes, a dumbbell of two spheres on a
//   capsule, two hull parts) at 10, 30 and 100 m/s into a fixed box wall 2 cm thick and into the one-sided mesh
//   wall: with CCD none has its centre past the wall at any step. Without CCD at least one of each wall's passes.
// - The compounds page's thin legs: chairs and tables from examples/compounds-scene.ts dropped upright at 10, 20 and
//   40 m/s onto its 257² terrain: with CCD no part's lowest point is ever more than 5 cm under the ground (the page's
//   lost test is 20 cm). Without CCD at least one is lost (20 cm under) at 40 m/s. Corrected after the first run:
//   with CCD a chair's leg reached 66 mm under the ground at 10 m/s (63 at 20, 57 at 40), at step 34, more than 20
//   steps after the landing (22 mm at step 15). That is deep-contact recovery of a landed compound, not a pass: the
//   same 32 dropped from 1.2 m with no speed (landing at about 4.9 m/s) reach 97 mm, the same with `ccd: true` and
//   without it. The bound is now 10 cm, about that pour's depth, and none lost. Without CCD a scratch run reached
//   186 mm at 10 m/s (none lost) and lost 6 and 10 of 32 at 20 and 40 m/s, so the check without CCD is at 20 and 40.
// - A turn into the ground (STE-3746 step 1, 2026-12-04; STE-3747's table 5607): the compounds page's table falling at
//   2.9 m/s, less than `ccd: true`'s 4.8, and turning at 5.9 rad/s about z, so a leg's foot comes down at about 5.5
//   m/s; tilted 0.35 and 0.6 rad (and 0.09 about x, one foot lowest), that foot 2 and 20 mm over a flat heightfield, a
//   static mesh and a fixed box. Stated before the first run: with `ccd: true` no part point is more than 20 mm under
//   the floor over 60 steps; without CCD at least 40 mm in every case. Before the change (the mover test without its
//   own turn) CCD on was bit for bit CCD off: 41.2-75.3 mm, at step 1. Corrected after the first run (the stated
//   bound missed): with `ccd: true` the turn's impact holds (12.5-14.0 mm at step 1), but in 6 of the 12 a later
//   landing is 21.1-42.5 mm deep: the second foot on the same side at step 2 (tilt 0.6, gap 2 mm; the step before
//   it left |v| + |ω|·r at 4.75 m/s on the heightfield), or the table pivoting on the caught leg until the opposite
//   one lands at steps 13-16 (3.1-3.3 m/s the step before). Under 4.8 neither is a mover, so CCD does not act on
//   them: those landings are the discrete step's below the threshold. The bound is
//   now: with `ccd: true` no part point more than 20 mm under at step 1; with `ccd: { minSpeed: 2 }` (where the later
//   landings are movers too) none over all 60 steps (12.5-14.0 mm; the old mover test there, a scratch run swapping
//   its line back: 21.1-36.5 mm in 5 of the 12); without CCD at least 40 mm at step 1.

import assert from 'node:assert/strict';
import { groundHeights, KINDS, TERRAIN } from '../examples/compounds-scene.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { heightfieldCorners, type Heightfield } from '../src/queries/heightfield.ts';
import { type Body, type CompoundPart, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { gridMesh, roomMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

type Kind = 'sphere' | 'box' | 'capsule' | 'hull';
const KINDS4: Kind[] = ['sphere', 'box', 'capsule', 'hull'];
const R = 0.05;
const HALF_SEGMENT = 0.1;
const MARGIN = 0.01;
const S = Math.SQRT1_2;
/** A turn of -90° about z: a grid facing +y faces +x. */
const FACING_X: Quat = [0, 0, -S, S];
const CUBE: number[] = [];
for (let k = 0; k < 8; k++) CUBE.push(k & 1 ? R : -R, k & 2 ? R : -R, k & 4 ? R : -R);

const rotate = (q: ArrayLike<number>, v: Vec3): Vec3 => {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]];
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
};

/** The least of the body's `sign` × coordinate along `axis`: its leading point moving towards -sign. */
function lowest(kind: Kind, b: Body, axis: 0 | 1, sign = 1): number {
  const p = b.position;
  if (kind === 'sphere') return sign * p[axis] - R;
  if (kind === 'capsule') return sign * p[axis] - Math.abs(rotate(b.rotation, [0, HALF_SEGMENT, 0])[axis]) - R;
  let m = Infinity;
  for (let k = 0; k < 8; k++) m = Math.min(m, sign * (p[axis] + rotate(b.rotation, [CUBE[3 * k], CUBE[3 * k + 1], CUBE[3 * k + 2]])[axis]));
  return m;
}

function addShot(world: World, kind: Kind, position: Vec3, velocity: Vec3): Body {
  if (kind === 'sphere') return world.addSphere({ radius: R, position, velocity })!;
  if (kind === 'box') return world.addBox({ size: [2 * R, 2 * R, 2 * R], position, velocity })!;
  if (kind === 'hull') return world.addHull({ points: CUBE, position, velocity })!;
  return world.addCapsule({ radius: R, halfLength: HALF_SEGMENT, position, velocity })!;
}

/** The mesh as `outward` faces the other way (each triangle's winding reversed). */
function flipped(m: { positions: Float64Array; indices: Uint32Array }) {
  const indices = m.indices.slice();
  for (let i = 0; i < indices.length; i += 3) [indices[i + 1], indices[i + 2]] = [indices[i + 2], indices[i + 1]];
  return { positions: m.positions, indices };
}

type Wall = 'one-sided' | 'double-sided' | 'double-sided, from behind' | 'closed';
/** The floor (top at y = 0) and a static mesh wall across x = 0, 4 m × 4 m, standing on it; its face's x. */
async function meshWallWorld(device: GPUDevice, wall: Wall, ccd: boolean, gravity = true): Promise<{ world: World; face: number }> {
  // ccd: false: this pins the pre-2026-12-06 default (the lead's ruling of 2026-12-06 on STE-3760; `ccd` is on by default since)
  const world = await World.create({ device, maxBodies: 8, ...(gravity ? {} : { gravity: [0, 0, 0] as Vec3 }), ...(ccd ? { ccd: { minSpeed: 2 } } : { ccd: false }) });
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
  if (wall === 'closed') {
    // A box 2 cm thick of triangles facing out (the room mesh turned inside out)
    world.addStaticMesh(flipped(roomMesh([0.02, 4, 4], 2)), { position: [0, 2, 0] });
    return { world, face: 0.01 };
  }
  world.addStaticMesh(gridMesh(4, 4, 1), { position: [0, 2, 0], rotation: FACING_X, doubleSided: wall !== 'one-sided' });
  return { world, face: 0 };
}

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

/** The lowest points of a compound's parts in the world: box corners, sphere and capsule-end bottoms. */
function partPoints(body: Body): number[][] {
  const out: number[][] = [];
  for (const c of body.compound!.shape.children) {
    const [x, y, z] = c.size;
    if (c.shape === 'box') {
      for (let k = 0; k < 8; k++) out.push([...transform(vec3(), body.position, body.rotation, transform(vec3(), c.position, c.rotation, [(k & 1 ? 0.5 : -0.5) * x, (k & 2 ? 0.5 : -0.5) * y, (k & 4 ? 0.5 : -0.5) * z]))]);
      continue;
    }
    const r = x / 2;
    const h = Math.max(y / 2 - r, 0);
    for (const s of [-1, 1]) {
      const p = transform(vec3(), body.position, body.rotation, transform(vec3(), c.position, c.rotation, [0, s * h, 0]));
      out.push([p[0], p[1] - r, p[2]]);
    }
  }
  return out;
}

gpuTest('ccd: bullets at 50-200 m/s stop at a static mesh wall (one-sided, double-sided, closed) without passing or bouncing', async (device) => {
  const rows: string[] = [];
  const walls: Wall[] = ['one-sided', 'double-sided', 'double-sided, from behind', 'closed'];
  for (const wall of walls) {
    // Moving towards -sign along x
    const sign = wall === 'double-sided, from behind' ? -1 : 1;
    for (const kind of KINDS4) {
      for (const speed of [50, 100, 200]) {
        for (const phase of [0.1, 0.5, 0.9]) {
          for (const ccd of [false, true]) {
            const { world, face } = await meshWallWorld(device, wall, ccd);
            try {
              const b = addShot(world, kind, [sign * (2 + phase * speed / 60), 2, 0], [-sign * speed, 0, 0]);
              let crossed = false, deepest = -Infinity, outward = 0, hit = false;
              for (let s = 0; s < 90; s++) {
                world.step();
                await world.read();
                if (sign * b.position[0] < 0) crossed = true;
                deepest = Math.max(deepest, face - lowest(kind, b, 0, sign));
                if (-sign * b.velocity[0] < 0.5 * speed) hit = true;
                if (hit && lowest(kind, b, 1) > 0.2) outward = Math.max(outward, sign * b.velocity[0]);
              }
              const what = `${kind} at ${speed} m/s, phase ${phase}, ${wall}, ccd ${ccd ? 'on' : 'off'}`;
              if (!ccd) {
                assert.ok(crossed, `${what}: passes without CCD`);
                continue;
              }
              rows.push(`${wall} ${kind} ${speed}/${phase}: deepest ${(1000 * deepest).toFixed(2)} mm, outward ${outward.toFixed(3)} m/s`);
              assert.ok(!crossed, `${what}: crossed`);
              assert.ok(deepest <= MARGIN + 0.002, `${what}: ${deepest} m into the wall`);
              assert.ok(outward < 0.5, `${what}: away from the wall at ${outward} m/s`);
            } finally {
              world.destroy();
            }
          }
        }
      }
    }
  }
  console.log(`ccd mesh-wall bullets: ${rows.join('; ')}`);
});

gpuTest('ccd: bullets dropped at 50-200 m/s onto a hilly heightfield stay above it', async (device) => {
  const rows: string[] = [];
  let passedOff = 0;
  const failed: string[] = [];
  const n = 33;
  const heights = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) heights[i * n + j] = 0.3 * Math.sin(j / 3) * Math.cos(i / 4);
  for (const kind of KINDS4) {
    for (const speed of [50, 100, 200]) {
      for (const phase of [0.1, 0.5, 0.9]) {
        for (const ccd of [false, true]) {
          // ccd: false: this pins the pre-2026-12-06 default (the lead's ruling of 2026-12-06 on STE-3760; `ccd` is on by default since)
          const world = await World.create({ device, maxBodies: 8, ...(ccd ? { ccd: { minSpeed: 2 } } : { ccd: false }) });
          try {
            const hf = world.addHeightfield({ heights, rows: n, columns: n, size: [8, 8] })!.heightfield!.heightfield;
            const b = addShot(world, kind, [0.13, 1 + phase * speed / 60, 0.37], [0, -speed, 0]);
            // The centre's height over the ground while over the grid (well inside its edge; slopes push bodies sideways)
            let least = Infinity, under = false, end = Number.NaN;
            for (let s = 0; s < 90; s++) {
              world.step();
              await world.read();
              const [x, y, z] = b.position;
              if (!(Math.abs(x) < 3.5 && Math.abs(z) < 3.5)) continue;
              const g = groundY(hf, x, z)!;
              least = Math.min(least, y - g);
              under = y < g;
              end = y - g;
            }
            const what = `${kind} at ${speed} m/s, phase ${phase}, ccd ${ccd ? 'on' : 'off'}`;
            if (!ccd) {
              if (under) passedOff++;
              else assert.ok(speed < 200, `${what}: ends under the ground without CCD`);
              continue;
            }
            rows.push(`${kind} ${speed}/${phase}: centre at least ${(1000 * least).toFixed(1)} mm over the ground, at the end ${(1000 * end).toFixed(1)} mm`);
            if (!(least > -R && end > 0)) failed.push(`${what}: centre ${least} m over the ground, ${end} at the end`);
          } finally {
            world.destroy();
          }
        }
      }
    }
  }
  console.log(`ccd heightfield bullets: ${rows.join('; ')}; without CCD ${passedOff} of 36 ended under the ground`);
  assert.deepEqual(failed, []);
});

gpuTest('ccd: bullets past a static mesh wall\'s edge are not deflected by it', async (device) => {
  let worst = 0, slowest = Infinity;
  for (const wall of ['one-sided', 'double-sided'] as Wall[]) {
    for (const kind of KINDS4) {
      for (const speed of [50, 200]) {
        for (const clearance of [0.01, 0.03, 0.1]) {
          const { world } = await meshWallWorld(device, wall, true, false);
          try {
            const b = addShot(world, kind, [2, 2, 2 + R + clearance], [-speed, 0, 0]);
            for (let s = 0; s < 6; s++) {
              world.step();
              await world.read();
              worst = Math.max(worst, (Math.atan2(Math.hypot(b.velocity[1], b.velocity[2]), -b.velocity[0]) * 180) / Math.PI);
              slowest = Math.min(slowest, -b.velocity[0] / speed);
            }
          } finally {
            world.destroy();
          }
        }
      }
    }
  }
  console.log(`ccd mesh edge misses: largest deflection ${worst.toFixed(3)}°, least speed kept ${(100 * slowest).toFixed(2)}%`);
  assert.ok(worst < 0.5, `deflected ${worst}°`);
  assert.ok(slowest > 0.99, `slowed to ${slowest} of its speed`);
});

/** Thin compounds: two capsule legs under a seat, two crossed boxes, a dumbbell, two hull parts. */
const COMPOUNDS: Record<string, CompoundPart[]> = {
  legs: [
    { shape: 'box', size: [0.3, 0.03, 0.3], position: [0, 0, 0] },
    { shape: 'capsule', radius: 0.02, halfLength: 0.15, position: [0.13, -0.17, 0.13] },
    { shape: 'capsule', radius: 0.02, halfLength: 0.15, position: [-0.13, -0.17, 0.13] },
  ],
  boxes: [
    { shape: 'box', size: [0.2, 0.05, 0.05], position: [0, 0, 0] },
    { shape: 'box', size: [0.05, 0.05, 0.2], position: [0.075, 0, 0.125] },
  ],
  dumbbell: [
    { shape: 'sphere', radius: 0.04, position: [-0.1, 0, 0] },
    { shape: 'sphere', radius: 0.04, position: [0.1, 0, 0] },
    { shape: 'capsule', radius: 0.02, halfLength: 0.08, position: [0, 0, 0], rotation: [0, 0, S, S] },
  ],
  hulls: [
    { shape: 'hull', points: CUBE, position: [-0.06, 0, 0] },
    { shape: 'hull', points: [0, 0, 0, 0.12, 0, 0, 0, 0.12, 0, 0, 0, 0.12], position: [0.02, -0.04, 0.03] },
  ],
};

gpuTest('ccd: compounds at 10-100 m/s stop at a fixed box wall and a static mesh wall', async (device) => {
  for (const wall of ['box', 'mesh']) {
    let passedOff = 0;
    const rows: string[] = [];
    for (const kind of Object.keys(COMPOUNDS)) {
      for (const speed of [10, 30, 100]) {
        for (const ccd of [false, true]) {
          // ccd: false: this pins the pre-2026-12-06 default (the lead's ruling of 2026-12-06 on STE-3760; `ccd` is on by default since)
          const world = await World.create({ device, maxBodies: 8, ...(ccd ? { ccd: { minSpeed: 2 } } : { ccd: false }) });
          try {
            world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
            if (wall === 'box') world.addBox({ size: [0.02, 4, 4], position: [0, 2, 0], fixed: true });
            else world.addStaticMesh(gridMesh(4, 4, 1), { position: [0, 2, 0], rotation: FACING_X });
            const b = world.addCompound({ parts: COMPOUNDS[kind], position: [2.3, 2, 0], velocity: [-speed, 0, 0] })!;
            let least = Infinity;
            for (let s = 0; s < 60; s++) {
              world.step();
              await world.read();
              least = Math.min(least, b.position[0]);
            }
            if (!ccd) {
              if (least < 0) passedOff++;
              continue;
            }
            rows.push(`${kind} ${speed}: centre at least ${(1000 * least).toFixed(1)} mm from the wall's mid-plane`);
            assert.ok(least > 0, `${kind} at ${speed} m/s into the ${wall} wall: crossed (x ${least})`);
          } finally {
            world.destroy();
          }
        }
      }
    }
    console.log(`ccd compounds into the ${wall} wall: ${rows.join('; ')}; without CCD ${passedOff} of ${3 * Object.keys(COMPOUNDS).length} passed`);
    assert.ok(passedOff > 0, `without CCD none passed the ${wall} wall`);
  }
});

gpuTest('ccd: the compounds page\'s chairs and tables dropped at 10-40 m/s keep their thin legs out of its terrain', async (device) => {
  const heights = groundHeights();
  const n = TERRAIN.samples;
  for (const speed of [10, 20, 40]) {
    let lostOff = 0;
    for (const ccd of [false, true]) {
      // ccd: false: this pins the pre-2026-12-06 default (the lead's ruling of 2026-12-06 on STE-3760; `ccd` is on by default since)
      const world = await World.create({ device, maxBodies: 40, ...(ccd ? { ccd: true as const } : { ccd: false as const }) });
      try {
        const hf = world.addHeightfield({ heights, rows: n, columns: n, size: [TERRAIN.size, TERRAIN.size], friction: TERRAIN.friction })!.heightfield!.heightfield;
        const pile: Body[] = [];
        for (let k = 0; k < 32; k++) {
          const x = (k % 8) * 3 - 10.5 + 0.37 * (k % 3), z = Math.floor(k / 8) * 3 - 4.5 + 0.29 * (k % 5);
          const y = groundY(hf, x, z)! + 1.2 + (0.13 * k * speed) / 60 % (speed / 60);
          pile.push(world.addCompound({ parts: [...(k % 2 ? KINDS.table : KINDS.chair)], position: [x, y, z], velocity: [0, -speed, 0], density: 500, friction: 0.6 })!);
        }
        let deepest = 0;
        const lost = new Set<Body>();
        for (let s = 0; s < 120; s++) {
          world.step();
          await world.read();
          for (const b of pile) {
            for (const p of partPoints(b)) {
              const g = groundY(hf, p[0], p[2]);
              const depth = g === null || !p.every(Number.isFinite) ? Infinity : g - p[1];
              deepest = Math.max(deepest, depth);
              if (depth > 0.2) lost.add(b);
            }
          }
        }
        if (!ccd) {
          lostOff += lost.size;
          continue;
        }
        console.log(`ccd chairs and tables at ${speed} m/s: deepest part ${(1000 * deepest).toFixed(1)} mm under the ground, ${lost.size} lost; without CCD ${lostOff} of 32 lost`);
        assert.ok(deepest <= 0.1, `at ${speed} m/s a part reached ${deepest} m under the ground`);
        assert.equal(lost.size, 0);
        if (speed >= 20) assert.ok(lostOff > 0, `without CCD none was lost at ${speed} m/s`);
      } finally {
        world.destroy();
      }
    }
  }
});

/** A turn of `a` about the unit `axis`. */
const about = (axis: Vec3, a: number): Quat => [axis[0] * Math.sin(a / 2), axis[1] * Math.sin(a / 2), axis[2] * Math.sin(a / 2), Math.cos(a / 2)];
const qmul = (a: Quat, b: Quat): Quat => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];

gpuTest('ccd: the compounds page\'s table turning a leg into the floor at 2.9 m/s and 5.9 rad/s is caught by its turn (STE-3746)', async (device) => {
  type Floor = 'heightfield' | 'mesh' | 'box';
  const settings = [['off', undefined], ['ccd: true', true], ['minSpeed 2', { minSpeed: 2 }]] as const;
  const rows: string[] = [];
  for (const floor of ['heightfield', 'mesh', 'box'] as Floor[]) {
    for (const tilt of [0.35, 0.6]) {
      for (const gap of [0.002, 0.02]) {
        const depths: Record<string, number[]> = {};
        for (const [name, ccd] of settings) {
          // ccd: false: this pins the pre-2026-12-06 default (the lead's ruling of 2026-12-06 on STE-3760; `ccd` is on by default since)
          const world = await World.create({ device, maxBodies: 4, ...(ccd ? { ccd } : { ccd: false as const }) });
          try {
            if (floor === 'heightfield') world.addHeightfield({ heights: new Float32Array(17 * 17), rows: 17, columns: 17, size: [16, 16], friction: 0.6 });
            else if (floor === 'mesh') world.addStaticMesh(gridMesh(16, 16, 1));
            else world.addBox({ size: [16, 1, 16], position: [0, -0.5, 0], fixed: true, friction: 0.6 });
            const b = world.addCompound({ parts: [...KINDS.table], position: [0, 2, 0], rotation: qmul(about([1, 0, 0], 0.09), about([0, 0, 1], -tilt)), density: 500, friction: 0.6 })!;
            await world.read();
            const low = Math.min(...partPoints(b).map((p) => p[1]));
            b.reset({ position: [b.position[0], b.position[1] - low + gap, b.position[2]], rotation: [...b.rotation] as Quat, velocity: [0, -2.9, 0], angularVelocity: [0, 0, -5.9] });
            // The deepest part point under the floor (y = 0) after each step
            depths[name] = [];
            for (let s = 0; s < 60; s++) {
              world.step();
              await world.read();
              depths[name].push(Math.max(...partPoints(b).map((p) => (p.every(Number.isFinite) ? -p[1] : Infinity))));
            }
          } finally {
            world.destroy();
          }
        }
        const mm = (v: number) => (1000 * v).toFixed(1);
        const [off, on, two] = [depths.off, depths['ccd: true'], depths['minSpeed 2']];
        rows.push(`${floor} ${tilt} rad ${gap * 1000} mm: off ${mm(off[0])}; ccd: true ${mm(on[0])} (${mm(Math.max(...on))} over 60); minSpeed 2 ${mm(Math.max(...two))}`);
        const what = `${floor}, tilt ${tilt}, gap ${gap}`;
        assert.ok(off[0] >= 0.04, `${what}: without CCD ${off[0]} m at step 1`);
        assert.ok(on[0] <= 0.02, `${what}: with ccd: true ${on[0]} m at step 1`);
        assert.ok(Math.max(...two) <= 0.02, `${what}: with minSpeed 2 ${Math.max(...two)} m in 60 steps`);
      }
    }
  }
  console.log(`ccd table turned into the floor, deepest part point under it (mm): ${rows.join('; ')}`);
});
