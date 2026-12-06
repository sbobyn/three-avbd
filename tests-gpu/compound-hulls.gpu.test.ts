// Compound hull parts on the GPU (STE-3343 WC-10, 2026-12-04, docs/WORLD_COLLIDERS_DESIGN.md §3), through
// World.addCompound. The reference has no hull narrowphase, so a hull part is checked against the native hull body of
// its shape, which the hull narrowphase (src/avbd3d/gpu/wgsl-hull.ts) and WC-6 validated:
//   - a one-hull-part compound dropped onto a box floor, a bumpy mesh and the same heightfield, with a sphere, a box and
//     a second hull dropped onto it, takes the native hull's contacts every step (same points, keys compoundHullKey or
//     compoundMeshKey of the body's; hull vertex contacts among them since 2026-12-04, hullVertexContacts' default in
//     both worlds) and its path, with the contacts module's warm-start policies (reuseContacts,
//     matchNearest) off in both worlds; with the defaults (since 2026-12-04 the compound path warm-starts as the
//     contacts module does, tests-gpu/compound-warm-start.gpu.test.ts), it takes its path within 1 cm, and on the mesh
//     and the heightfield its contacts every step;
//   - a hashed clip index (compound-keys.ts repackHullFeature: clipped points from 16 on) whose key repeats costs at most
//     a warm start: two 31-sided cones base to base, the top one spinning, lose no contact and follow the native hulls
//     (contact reuse off, so that every step clips anew, and with the defaults);
//   - a native hull body meets compounds as its one-part compound does (2026-12-04: World collides them together);
//   - rays hit a hull part where they hit the native hull;
//   - every hull part variant of geometryContacts compiles (with hull vertex contacts too), and a World with particles
//     and particleMarginFraction set steps one;
//   - with ccd on and hull vertex contacts, a thin compound with a hull part stops at a thin wall and at rest takes
//     vertex contacts (2026-12-04);
//   - a pile of 600 compounds with hull parts settles in a bin.
// Bounds are stated before measuring and hold for the M4 Max only (docs/FINDINGS.md "Compound hull parts").

import assert from 'node:assert/strict';
import { COMPOUND_HULL_VERTEX_BIT, COMPOUND_MESH_FOLDED_BIT, compoundHullKey, compoundMeshKey } from '../src/avbd3d/gpu/compound-keys.ts';
import { SDF_ROLLING_BIT } from '../src/avbd3d/gpu/layout.ts';
import { makeRaycastWGSL } from '../src/avbd3d/gpu/raycast.ts';
import { makeGeometryContactsWGSL } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { compoundHullVertexContactsWGSL } from '../src/avbd3d/gpu/wgsl-hull-vertices.ts';
import { convexHull, type HullShape } from '../src/avbd3d/hull.ts';
import type { GpuContact } from '../src/avbd3d/gpu/solver.ts';
import { type Body, type CompoundPart, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { axisAngle } from '../tests/helpers/compounds.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

const norm = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);
const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/**
 * `h` with its points' frame its principal frame (centre 0, no turn): a hull body and a one-part compound of it are then
 * placed at the same pose to the bit (World.addHull and composeCompound each turn by `rotation` otherwise, and their
 * f64 products differ in the last bit, enough to break a tie between clipped points).
 */
const principal = (h: HullShape): HullShape => ({ ...h, center: [0, 0, 0], rotation: [0, 0, 0, 1] });

const qmul = (a: Quat, b: Quat): Quat => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];

/** A rock: the hull of `n` points on a squashed ellipsoid (seeded), in its principal frame. */
function rock(seed: number, n = 14, scale: Vec3 = [0.3, 0.2, 0.25]): HullShape {
  const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
  const points: number[] = [];
  for (let k = 0; k < n; k++) {
    const u = 2 * rand() - 1;
    const t = 2 * Math.PI * rand();
    const r = Math.sqrt(1 - u * u);
    points.push(scale[0] * r * Math.cos(t), scale[1] * u, scale[2] * r * Math.sin(t));
  }
  return principal(convexHull(points)!);
}

/** A cone of 31-sided base (radius r) and height `apex`: 32 vertices, in its principal frame. */
function cone(r: number, apex: number): HullShape {
  const points: number[] = [0, apex, 0];
  for (let k = 0; k < 31; k++) points.push(r * Math.cos((2 * Math.PI * k) / 31), 0, r * Math.sin((2 * Math.PI * k) / 31));
  return principal(convexHull(points)!);
}

/** The surface: gentle hills, y up (as tests-gpu/compound-mesh.gpu.test.ts). */
const height = (x: number, z: number) => 0.35 * Math.sin(x / 1.7) * Math.cos(z / 2.3) + 0.05 * Math.sin(3.1 * x + 1.3 * z);
const CELLS = 40;
const CELL = 0.5;

function addSurface(world: World, kind: 'floor' | 'mesh' | 'heightfield'): Body {
  if (kind === 'floor') return world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true, friction: 0.6 })!;
  if (kind === 'mesh') return world.addStaticMesh(gridMesh(CELLS, CELLS, CELL, height, true), { friction: 0.6 })!;
  const n = CELLS + 1;
  const heights = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) heights[i * n + j] = height((j - CELLS / 2) * CELL, (i - CELLS / 2) * CELL);
  return world.addHeightfield({ heights, rows: n, columns: n, size: [CELLS * CELL, CELLS * CELL], friction: 0.6 })!;
}

/**
 * The compound world's twin of a native contact: same pair, the key the part's contact takes (`hulls`: the pair's
 * hull bodies, whose keys are repacked; a mesh or heightfield pair's compoundMeshKey), the nearest such point (a
 * hashed key may repeat). Rolling bits aside: the native path marks rolling by shape, not by key.
 */
function twinOf(c: GpuContact, b: GpuContact[], hulls: Set<number>, surface: number | null): GpuContact | undefined {
  if (b.length === 0) return undefined;
  if (!hulls.has(c.a) && !hulls.has(c.b)) return b.find((k) => k.a === c.a && k.b === c.b && k.feature === c.feature && dist(k.rA, c.rA) < 1e-4);
  const key = c.a === surface || c.b === surface ? compoundMeshKey(c.feature, 0) : compoundHullKey(c.feature & 0x3ffffff, 0, 0, false);
  const strip = (k: number) => (k & ~SDF_ROLLING_BIT) >>> 0;
  let best: GpuContact | undefined;
  for (const k of b) {
    if (k.a !== c.a || k.b !== c.b || strip(k.feature) !== strip(key)) continue;
    if (!best || dist(k.rA, c.rA) < dist(best.rA, c.rA)) best = k;
  }
  return best;
}

gpuTest('a one-hull-part compound takes the native hull body\'s contacts and path, on a floor, a mesh and a heightfield, under a sphere, a box and a hull', async (device) => {
  const report: string[] = [];
  const lower = rock(7);
  const upper = rock(19, 12, [0.2, 0.15, 0.2]);
  const tilt = axisAngle([0.3, 0.2, 0.93], 0.6) as Quat;
  for (const defaults of [false, true]) for (const surface of ['floor', 'mesh', 'heightfield'] as const) {
    // 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702. Hull parts had no hull
    // vertex contacts then, so these Worlds passed `hullVertexContacts: false`; since STE-3343 (2026-12-04) hull parts
    // take them with the option (wgsl-hull-vertices.ts compoundHullVertexContactsWGSL), and both Worlds have the default
    const worlds = await Promise.all([World.create({ device, maxBodies: 8 }), World.create({ device, maxBodies: 8 })]);
    // Contacts compared every step but on the floor with the defaults: there a pair's reuse is decided by a tolerance on
    // the bodies' moves, which f32 round-off between the two paths' modules can tip one step apart
    const contacts = !defaults || surface !== 'floor';
    const where = `${surface}${defaults ? ' (defaults)' : ''}`;
    try {
      assert.ok(worlds[0].hullsEnabled, 'the native twin needs hulls as hulls');
      // The contacts module's warm-start policies off (above), or the defaults
      if (!defaults) {
        for (const w of worlds) {
          w.solver.params.reuseContacts = false;
          w.solver.params.matchNearest = false;
        }
      }
      const ground = worlds.map((w) => addSurface(w, surface))[0];
      const at = (x: number, y: number, z: number): Vec3 => [x, y + (surface === 'floor' ? 0 : height(x, z)), z];
      // Same slots in both worlds: the lower hull, a sphere, a box, the upper hull
      const poses = [
        { position: at(1.3, 0.6, -0.7), rotation: tilt, velocity: [0.6, -1, 0.3] as Vec3 },
        { position: at(1.4, 1.6, -0.6), rotation: [0, 0, 0, 1] as Quat, velocity: [0, 0, 0] as Vec3 },
        { position: at(1.2, 2.4, -0.8), rotation: axisAngle([1, 0, 0], 0.3) as Quat, velocity: [0, 0, 0] as Vec3 },
        { position: at(1.3, 3.2, -0.7), rotation: axisAngle([0, 0, 1], 0.4) as Quat, velocity: [0, 0, 0] as Vec3 },
      ];
      const native: Body[] = [
        worlds[0].addHull({ shape: lower, density: 300, friction: 0.5, ...poses[0] })!,
        worlds[0].addSphere({ radius: 0.12, density: 300, friction: 0.5, ...poses[1] })!,
        worlds[0].addBox({ size: [0.2, 0.15, 0.25], density: 300, friction: 0.5, ...poses[2] })!,
        worlds[0].addHull({ shape: upper, density: 300, friction: 0.5, ...poses[3] })!,
      ];
      const parts: Body[] = [
        worlds[1].addCompound({ parts: [{ shape: 'hull', hull: lower }], density: 300, friction: 0.5, ...poses[0] })!,
        worlds[1].addSphere({ radius: 0.12, density: 300, friction: 0.5, ...poses[1] })!,
        worlds[1].addBox({ size: [0.2, 0.15, 0.25], density: 300, friction: 0.5, ...poses[2] })!,
        worlds[1].addCompound({ parts: [{ shape: 'hull', hull: upper }], density: 300, friction: 0.5, ...poses[3] })!,
      ];
      parts.forEach((p, k) => assert.equal(p.index, native[k].index, 'the same slots'));
      const hulls = new Set([native[0].index, native[3].index]);
      const pairs = new Set<string>();
      const surfaceIndex = surface === 'floor' ? null : ground.index;
      let firstContact = -1;
      let vertexContacts = 0;
      let worstPoint = 0;
      let worst = 0;
      for (let step = 0; step < 180; step++) {
        worlds.forEach((w) => w.step());
        const [a, b] = await Promise.all(worlds.map((w) => w.solver.readContactList()));
        if (firstContact < 0 && a.some((c) => hulls.has(c.a) || hulls.has(c.b))) firstContact = step;
        for (const c of a) if (hulls.has(c.a) || hulls.has(c.b)) pairs.add(`${c.a}-${c.b}`);
        // Hull vertex contacts (wgsl-hull-vertices.ts: a face contact's clipped point index 128 + the vertex)
        vertexContacts += a.filter((c) => (hulls.has(c.a) || hulls.has(c.b)) && ((c.feature >>> 24) & 3) < 2 && (c.feature & 0xff) >= 128).length;
        // Contact for contact: as many, each native one's twin under the part's key
        if (contacts) {
          assert.equal(b.length, a.length, `${where}, step ${step}: contact count`);
          for (const c of a) {
            const twin = twinOf(c, b, hulls, surfaceIndex);
            assert.ok(twin, `${where}, step ${step}: pair ${c.a}-${c.b} key ${c.feature.toString(16)} not found (${b.filter((k) => k.a === c.a && k.b === c.b).map((k) => k.feature.toString(16))})`);
            worstPoint = Math.max(worstPoint, dist(twin.rA, c.rA), dist(twin.rB, c.rB));
          }
        }
        if (step % 10 === 9) {
          await Promise.all(worlds.map((w) => w.read()));
          for (let k = 0; k < 4; k++) worst = Math.max(worst, dist(native[k].position, parts[k].position));
        }
      }
      report.push(`${where}: hull pairs touched ${[...pairs].join(', ')}; first contact at step ${firstContact}; ${vertexContacts} hull vertex contacts; contact points ${contacts ? `within ${worstPoint.toExponential(2)} m` : 'not compared'}, paths within ${worst.toExponential(2)} m over 3 s (at rest: lower hull y ${parts[0].position[1].toFixed(3)}, upper ${parts[3].position[1].toFixed(3)})`);
      // The construction: the lower hull met the ground, the sphere, the box and the upper hull
      assert.ok(pairs.size >= 4, `${where}: hull pairs ${[...pairs]}`);
      // and took hull vertex contacts (since 2026-12-04 in both worlds; 156-800 measured)
      assert.ok(vertexContacts > 0, `${where}: no hull vertex contacts`);
      // Bounds stated before measuring: contacts 1e-5 m (f32 round-off of the part's pose), paths 1 mm over 3 s with the
      // policies off; with the defaults, the first run's 1 cm (restored 2026-12-04 with the compound warm-start fix:
      // it failed before it at 4.4 cm on the heightfield) and contacts 1e-5 m
      assert.ok(worstPoint < 1e-5, `${where}: contact points ${worstPoint}`);
      assert.ok(worst < (defaults ? 1e-2 : 1e-3), `${where}: path ${worst}`);
    } finally {
      worlds.forEach((w) => w.destroy());
    }
  }
  console.log(report.join('\n'));
});

gpuTest('a native hull body meets compounds as its one-part compound does: on a compound slab, under a compound rock pair and a mallet', async (device) => {
  // STE-3343, 2026-12-04: World collides native hull bodies with compounds (until then refused), as hull pieces of the
  // compound variant (wgsl-compound.ts bodyPiece). Twin worlds, the same slots: a native hull, or the one-part compound
  // of its hull, resting on a fixed two-part compound slab, with a compound rock pair and a mallet dropped onto it.
  // Bounds stated before measuring, as the twin above: with the warm-start policies off, the same contacts every step
  // (the native hull's pairs with compounds take the same compound path, child 0 for the body) and paths within 1 mm;
  // with the defaults, paths within 1 cm.
  const lower = rock(7);
  const rocks = [rock(3, 12, [0.2, 0.14, 0.17]), rock(5, 14, [0.17, 0.17, 0.14]), rock(11, 10, [0.15, 0.2, 0.15])];
  const report: string[] = [];
  for (const defaults of [false, true]) {
    const worlds = await Promise.all([World.create({ device, maxBodies: 8 }), World.create({ device, maxBodies: 8 })]);
    const where = defaults ? 'defaults' : 'policies off';
    try {
      assert.ok(worlds[0].hullsEnabled, 'the native hull needs hulls as hulls');
      if (!defaults) {
        for (const w of worlds) {
          w.solver.params.reuseContacts = false;
          w.solver.params.matchNearest = false;
        }
      }
      const add = (w: World, native: boolean) => {
        w.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true, friction: 0.6 });
        w.addCompound({ parts: [{ shape: 'box', size: [1.6, 0.1, 1.6] }, { shape: 'box', size: [0.1, 0.3, 1.6], position: [0.75, 0.2, 0] }], position: [0, 0.05, 0], fixed: true, friction: 0.6 });
        const pose = { position: [0.1, 0.4, -0.05] as Vec3, rotation: axisAngle([0.3, 0.2, 0.93], 0.6) as Quat, density: 300, friction: 0.5 };
        const hull = native ? w.addHull({ shape: lower, ...pose })! : w.addCompound({ parts: [{ shape: 'hull', hull: lower }], ...pose })!;
        const pair = w.addCompound({ parts: [{ shape: 'hull', hull: rocks[0] }, { shape: 'hull', hull: rocks[1], position: [0.25, 0.05, 0] }], position: [0, 1.0, 0], rotation: axisAngle([1, 0, 0], 0.3) as Quat, density: 300, friction: 0.5 })!;
        const mallet = w.addCompound({ parts: [{ shape: 'box', size: [0.06, 0.06, 0.5] }, { shape: 'hull', hull: rocks[2], position: [0, 0, 0.3] }], position: [0.15, 1.6, -0.1], rotation: axisAngle([0, 0, 1], 0.4) as Quat, density: 300, friction: 0.5 })!;
        return [hull, pair, mallet];
      };
      const native = add(worlds[0], true);
      const parts = add(worlds[1], false);
      assert.equal(native[0].shape, 'hull');
      native.forEach((b, k) => assert.equal(b.index, parts[k].index, 'the same slots'));
      const hullIndex = native[0].index;
      const touched = new Set<number>();
      let worstPoint = 0;
      let worst = 0;
      for (let step = 0; step < 180; step++) {
        worlds.forEach((w) => w.step());
        const [a, b] = await Promise.all(worlds.map((w) => w.solver.readContactList()));
        for (const c of a) if (c.a === hullIndex || c.b === hullIndex) touched.add(c.a === hullIndex ? c.b : c.a);
        if (!defaults) {
          assert.equal(b.length, a.length, `${where}, step ${step}: contact count`);
          for (const c of a) {
            const twin = b.find((k) => k.a === c.a && k.b === c.b && dist(k.rA, c.rA) < 1e-4) ?? b.find((k) => k.a === c.a && k.b === c.b);
            assert.ok(twin, `${where}, step ${step}: pair ${c.a}-${c.b} not found`);
            worstPoint = Math.max(worstPoint, dist(twin.rA, c.rA), dist(twin.rB, c.rB));
          }
        }
        if (step % 10 === 9) {
          await Promise.all(worlds.map((w) => w.read()));
          for (let k = 0; k < 3; k++) worst = Math.max(worst, dist(native[k].position, parts[k].position));
        }
      }
      report.push(`${where}: the native hull touched bodies ${[...touched].sort().join(', ')}; contact points ${defaults ? 'not compared' : `within ${worstPoint.toExponential(2)} m`}, paths within ${worst.toExponential(2)} m over 3 s (at rest: hull y ${native[0].position[1].toFixed(3)}, pair ${native[1].position[1].toFixed(3)}, mallet ${native[2].position[1].toFixed(3)})`);
      // The construction: the hull met the slab (slot 1) and at least one of the compounds dropped on it
      assert.ok(touched.has(1) && (touched.has(native[1].index) || touched.has(native[2].index)), `${where}: touched ${[...touched]}`);
      if (!defaults) assert.ok(worstPoint < 1e-5, `${where}: contact points ${worstPoint}`);
      assert.ok(worst < (defaults ? 1e-2 : 1e-3), `${where}: path ${worst}`);
    } finally {
      worlds.forEach((w) => w.destroy());
    }
  }
  console.log(report.join('\n'));
});

gpuTest('a hashed clip index whose key repeats costs no contact: a cone spinning on a cone follows the native hulls', async (device) => {
  // Two 31-sided bases face to face, one turned by half a side: their overlap is a 62-gon, so the top's base clipped by
  // the bottom's side planes keeps points of index up to 61, hashed from 16 on (18 and 33 both hash to 3)
  const shape = cone(0.4, 0.3);
  assert.equal(shape.vertices.length / 3, 32);
  const base = shape.faces.find((f) => f.verts.length === 31)!;
  assert.ok(base, 'a 31-sided base');
  // The bottom cone turned so its base faces up (y), its apex below; the top one flipped onto it and turned half a side
  const n = base.normal;
  const axis: Vec3 = [n[2], 0, -n[0]];
  const tilt = Math.acos(Math.max(-1, Math.min(1, n[1])));
  const up = (norm(axis) > 1e-12 ? axisAngle(axis.map((v) => v / norm(axis)) as Vec3, tilt) : n[1] > 0 ? [0, 0, 0, 1] : axisAngle([1, 0, 0], Math.PI)) as Quat;
  const across: Vec3 = Math.abs(n[0]) < 0.9 ? [0, n[2], -n[1]] : [n[1], -n[0], 0];
  const flip = axisAngle(across.map((v) => v / norm(across)) as Vec3, Math.PI) as Quat;
  const half = axisAngle([n[0], n[1], n[2]], Math.PI / 31) as Quat;
  const topRotation = qmul(up, qmul(flip, half));
  // The bottom's base plane at y = base.d; the top's (offset base.d from its centre, downwards) just above it
  const lowerPose = { rotation: up, position: [0, 0, 0] as Vec3 };
  const upperPose = { rotation: topRotation, position: [0, 2 * base.d + 0.001, 0] as Vec3 };
  for (const reuse of [false, true]) {
    const worlds = await Promise.all([World.create({ device, maxBodies: 4 }), World.create({ device, maxBodies: 4 })]);
    try {
      assert.ok(worlds[0].hullsEnabled);
      // Contact reuse off, so that every step clips anew (nearest matching stays on), then the defaults
      if (!reuse) for (const w of worlds) w.solver.params.reuseContacts = false;
      const spin = { velocity: [0, 0, 0] as Vec3, angularVelocity: [0, 2, 0] as Vec3 };
      // The bottom's base at y 0, the top's resting on it (each body sits at its centre of mass)
      const lower = [worlds[0].addHull({ shape, fixed: true, friction: 0.1, ...lowerPose })!, worlds[1].addCompound({ parts: [{ shape: 'hull', hull: shape }], fixed: true, friction: 0.1, ...lowerPose })!];
      const upper = [
        worlds[0].addHull({ shape, density: 300, friction: 0.1, ...upperPose, ...spin })!,
        worlds[1].addCompound({ parts: [{ shape: 'hull', hull: shape }], density: 300, friction: 0.1, ...upperPose, ...spin })!,
      ];
      assert.equal(upper[1].index, upper[0].index);
      const hulls = new Set([lower[0].index, upper[0].index]);
      let folded = 0;
      let repeated = 0;
      let passed = 0;
      let previous = new Map<number, number>();
      const sticking = [0, 0];
      let firstContact = -1;
      let firstOther = -1;
      for (let step = 0; step < 120; step++) {
        worlds.forEach((w) => w.step());
        const [a, b] = await Promise.all(worlds.map((w) => w.solver.readContactList()));
        // No contact lost: as many every step
        assert.equal(b.length, a.length, `step ${step}: contact count`);
        if (firstContact < 0 && a.length > 0) firstContact = step;
        const current = new Map<number, number>();
        let same = true;
        for (const c of a) {
          const key = compoundHullKey(c.feature & 0x3ffffff, 0, 0, false);
          if (key & COMPOUND_MESH_FOLDED_BIT) folded++;
          if (current.has(key)) repeated++;
          // A hashed key that stood for another clipped point the step before
          if (previous.has(key) && previous.get(key) !== (c.feature & 0xff)) passed++;
          current.set(key, c.feature & 0xff);
          const twin = twinOf(c, b, hulls, null);
          if (!twin || dist(twin.rA, c.rA) >= 1e-5 || dist(twin.rB, c.rB) >= 1e-5) same = false;
        }
        if (!same && firstOther < 0) firstOther = step;
        if (firstContact >= 0 && step < firstContact + 5) assert.ok(same, `step ${step} (first contact ${firstContact}): native ${a.map((k) => k.feature.toString(16))}, parts ${b.map((k) => k.feature.toString(16))}`);
        previous = current;
        sticking[0] += a.filter((c) => c.stick).length;
        sticking[1] += b.filter((c) => c.stick).length;
      }
      await Promise.all(worlds.map((w) => w.read()));
      const apart = dist(upper[0].position, upper[1].position);
      // How far each turned (the angle between its start and end rotations), and how far apart the two end rotations are
      const angle = (q: ArrayLike<number>, r: ArrayLike<number>) => 2 * Math.acos(Math.min(1, Math.abs(q[0] * r[0] + q[1] * r[1] + q[2] * r[2] + q[3] * r[3])));
      const turned = upper.map((u) => angle(u.rotation, topRotation));
      const turnApart = angle(upper[0].rotation, upper[1].rotation);
      console.log(`cone on cone${reuse ? ' (defaults)' : ''}: ${folded} contacts with hashed keys, ${repeated} repeated within a step, ${passed} passed from one clipped point to another between steps; contacts the native hulls' from step ${firstContact} until step ${firstOther < 0 ? 'the end' : firstOther}; sticking contacts ${sticking[1]} (the native hulls ${sticking[0]}); after 2 s the top cone ${apart.toExponential(2)} m and ${turnApart.toExponential(2)} rad from its twin, having turned ${turned[1].toFixed(3)} rad (its twin ${turned[0].toFixed(3)})`);
      // The construction holds: a hashed key repeated, within a step or from one to the next, while the cone turned
      assert.ok(repeated + passed > 0, 'no hashed key repeated');
      assert.ok(turned[0] > 0.2, `the cone turned ${turned[0]} rad`);
      // Bounds: the first 5 steps of contact as the native hulls' and as many contacts every step (above), and after 2 s
      // the top cone within 1 mm of its twin, all stated before measuring; its turn within 1e-3 rad of its twin's (stated
      // after the first run, whose spin assertion compared two cones at rest: both had stopped). With the defaults the
      // same (the first run's 1 mm restored 2026-12-04 with the compound warm-start fix: it failed before it at 1.36 mm)
      assert.ok(apart < 1e-3, `apart ${apart}`);
      assert.ok(turnApart < 1e-3, `turn apart ${turnApart}`);
    } finally {
      worlds.forEach((w) => w.destroy());
    }
  }
});

gpuTest('a ray hits a hull part where it hits the native hull', async (device) => {
  const worlds = await Promise.all([World.create({ device, maxBodies: 4 }), World.create({ device, maxBodies: 4 })]);
  try {
    const shape = rock(7);
    const pose = { position: [0.2, 0.5, -0.1] as Vec3, rotation: axisAngle([0.3, 0.2, 0.93], 0.6) as Quat, fixed: true };
    const body = worlds[0].addHull({ shape, ...pose })!;
    // The part beside a box part, so the ray must pick it among the parts
    const compound = worlds[1].addCompound({ parts: [{ shape: 'hull', hull: shape }, { shape: 'box', size: [0.2, 0.2, 0.2], position: [1, 0, 0] }], ...pose })!;
    const rays = [
      { origin: [0.2, 3, -0.1] as Vec3, direction: [0, -1, 0] as Vec3 },
      { origin: [-2, 0.5, -0.1] as Vec3, direction: [1, 0, 0] as Vec3 },
      { origin: [0.3, 0.6, 2] as Vec3, direction: [0, 0, -1] as Vec3 },
      { origin: [1.5, 2, 1] as Vec3, direction: [-0.6, -0.7, -0.4] as Vec3 },
      { origin: [0.2, 0.5, -0.1] as Vec3, direction: [0, 1, 0] as Vec3 },
    ];
    const [a, b] = await Promise.all(worlds.map((w) => w.raycasts(rays)));
    rays.forEach((_, i) => {
      assert.ok(a[i] && a[i]!.body === body, `ray ${i}: the native hull`);
      assert.ok(b[i] && b[i]!.body === compound, `ray ${i}: the part`);
      assert.ok(Math.abs(a[i]!.distance - b[i]!.distance) < 1e-5, `ray ${i}: ${b[i]!.distance} vs ${a[i]!.distance}`);
      assert.ok(dist(a[i]!.normal, b[i]!.normal) < 1e-5, `ray ${i}: normal ${b[i]!.normal} vs ${a[i]!.normal}`);
    });
  } finally {
    worlds.forEach((w) => w.destroy());
  }
});

gpuTest('every hull part variant of geometryContacts (with and without hull vertex contacts) and the raycast compiles; particles with a margin step beside one', async (device) => {
  const codes: [string, string][] = [];
  for (let k = 0; k < 32; k++) {
    const [capsules, heightfields, boxes, hulls, meshes] = [1, 2, 4, 8, 16].map((b) => (k & b) !== 0);
    codes.push([`geometryContacts ${k.toString(2)}`, makeGeometryContactsWGSL(capsules, heightfields, boxes, hulls, true, meshes, true)]);
    codes.push([`geometryContacts ${k.toString(2)} with hull vertex contacts`, compoundHullVertexContactsWGSL(makeGeometryContactsWGSL(capsules, heightfields, boxes, hulls, true, meshes, true), true)]);
    if (k < 4) codes.push([`raycast ${k.toString(2)}`, makeRaycastWGSL(capsules, true, heightfields, true)]);
  }
  for (const [name, code] of codes) {
    const info = await device.createShaderModule({ code }).getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    assert.deepEqual(errors.map((m) => m.message), [], name);
  }
  // (The cloth worker's particle margin rewrites the contacts modules and emitStaged: a World with it steps one)
  const world = await World.create({ device, maxBodies: 8, maxParticles: 64, particleMarginFraction: 0.5 });
  try {
    world.addStaticMesh(gridMesh(4, 4, 1));
    const part = world.addCompound({ parts: [{ shape: 'hull', hull: rock(7) }, { shape: 'box', size: [0.2, 0.2, 0.4], position: [0, 0, 0.3] }], position: [0, 0.6, 0] })!;
    for (let k = 0; k < 30; k++) world.step();
    await world.read();
    assert.ok(part.position.every(Number.isFinite) && part.position[1] > 0, `at rest on the mesh: ${part.position}`);
  } finally {
    world.destroy();
  }
});

gpuTest('with ccd on and hull vertex contacts (the default), a thin compound with a hull part stops at a thin wall at 30 and 100 m/s, and at rest takes vertex contacts', async (device) => {
  // STE-3343, 2026-12-04: the geometry module with hull parts carries both rewrites (CCD's, WC-13 slice 2, then the hull
  // vertex contacts; tests/compound-variant.test.ts checks the text). A flat rock and a rod; bounds stated before
  // measuring: with CCD the centre never crosses the wall's mid-plane, without it some run does (so the scene can pass),
  // and at rest the rock takes hull vertex contacts (bit 27 keys)
  const parts: CompoundPart[] = [{ shape: 'hull', hull: rock(23, 12, [0.15, 0.03, 0.15]) }, { shape: 'box', size: [0.03, 0.03, 0.3], position: [0, 0.03, 0.1] }];
  const rows: string[] = [];
  let passedOff = 0;
  for (const speed of [30, 100]) {
    for (const ccd of [false, true]) {
      // ccd: false: this pins the pre-2026-12-06 default (the lead's ruling of 2026-12-06 on STE-3760; `ccd` is on by default since)
      const world = await World.create({ device, maxBodies: 8, ...(ccd ? { ccd: { minSpeed: 2 } } : { ccd: false }) });
      try {
        world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
        world.addBox({ size: [0.02, 4, 4], position: [0, 2, 0], fixed: true });
        const b = world.addCompound({ parts, position: [2.3, 2, 0], velocity: [-speed, 0, 0] })!;
        let least = Infinity;
        for (let step = 0; step < 60; step++) {
          world.step();
          await world.read();
          least = Math.min(least, b.position[0]);
        }
        if (!ccd) {
          if (least < 0) passedOff++;
          continue;
        }
        rows.push(`${speed} m/s: centre at least ${(1000 * least).toFixed(1)} mm from the wall's mid-plane`);
        assert.ok(least > 0, `at ${speed} m/s: crossed the wall (x ${least})`);
      } finally {
        world.destroy();
      }
    }
  }
  // Its resting twin, CCD on: set down tilted just above the floor
  const world = await World.create({ device, maxBodies: 8, ccd: { minSpeed: 2 } });
  let vertexContacts = 0;
  try {
    assert.equal(world.solver.hullVertexContacts, true);
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
    const b = world.addCompound({ parts, position: [0, 0.2, 0], rotation: axisAngle([1, 0, 0.4], 0.3) as Quat })!;
    for (let step = 0; step < 120; step++) {
      world.step();
      const contacts = await world.solver.readContactList();
      vertexContacts += contacts.filter((c) => (c.a === b.index || c.b === b.index) && (c.feature & COMPOUND_HULL_VERTEX_BIT) !== 0).length;
    }
    await world.read();
    rows.push(`at rest: ${vertexContacts} hull vertex contacts over 2 s, centre y ${b.position[1].toFixed(4)}`);
  } finally {
    world.destroy();
  }
  console.log(`ccd and hull vertex contacts on a hull part: ${rows.join('; ')}; without CCD ${passedOff} of 2 passed`);
  assert.ok(passedOff > 0, 'without CCD none passed the wall');
  assert.ok(vertexContacts > 0, 'no hull vertex contacts at rest');
});

gpuTest('a pile of 600 compounds with hull parts (rock pairs, mallets, rock-and-ball) in a bin stays finite and settles', async (device) => {
  const world = await World.create({ device, maxBodies: 700 });
  try {
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    for (const [x, z, sx, sz] of [[5.5, 0, 1, 10], [-5.5, 0, 1, 10], [0, 5.5, 10, 1], [0, -5.5, 10, 1]]) world.addBox({ size: [sx, 14, sz], position: [x, 7, z], fixed: true });
    const rocks = [rock(3, 12, [0.2, 0.14, 0.17]), rock(5, 14, [0.17, 0.17, 0.14]), rock(11, 10, [0.15, 0.2, 0.15])];
    const kinds: CompoundPart[][] = [
      [{ shape: 'hull', hull: rocks[0] }, { shape: 'hull', hull: rocks[1], position: [0.25, 0.05, 0] }],
      [{ shape: 'box', size: [0.06, 0.06, 0.5] }, { shape: 'hull', hull: rocks[2], position: [0, 0, 0.3] }],
      [{ shape: 'hull', hull: rocks[1] }, { shape: 'sphere', radius: 0.12, position: [0, 0.2, 0] }],
    ];
    let seed = 41;
    const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
    const bodies: Body[] = [];
    for (let k = 0; k < 600; k++) {
      const position: Vec3 = [(k % 10) * 0.9 - 4.05 + (rand() - 0.5) * 0.1, 0.5 + Math.floor(k / 100) * 0.9, (Math.floor(k / 10) % 10) * 0.9 - 4.05 + (rand() - 0.5) * 0.1];
      const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], rand() * Math.PI) as Quat;
      bodies.push(world.addCompound({ parts: kinds[k % 3], position, rotation, density: 500 })!);
    }
    assert.ok(bodies.every((b) => b?.shape === 'compound'));
    for (let r = 0; r < 60; r++) {
      for (let k = 0; k < 10; k++) world.step();
      await world.read();
    }
    // Step time once settling has begun (a read every 10 steps, as an app reads)
    const t0 = performance.now();
    for (let r = 0; r < 60; r++) {
      for (let k = 0; k < 10; k++) world.step();
      await world.read();
    }
    const ms = (performance.now() - t0) / 600;
    const storage = await world.readContactStorage();
    let fastest = 0, lowest = Infinity, outside = 0;
    for (const b of bodies) {
      assert.ok([...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity].every(Number.isFinite), 'finite');
      fastest = Math.max(fastest, norm(b.velocity));
      lowest = Math.min(lowest, b.position[1]);
      if (Math.abs(b.position[0]) > 5 || Math.abs(b.position[2]) > 5) outside++;
    }
    const moving = bodies.filter((b) => norm(b.velocity) > 0.02).length;
    const counters = await world.solver.readCounters();
    console.log(`pile of 600 compounds with hull parts after 20 s: ${ms.toFixed(2)} ms/step over the last 10 s (M4 Max, reads included); ${moving} above 2 cm/s, fastest ${fastest.toExponential(2)} m/s, lowest centre y ${lowest.toFixed(4)}, ${outside} outside the bin; ${counters.manifolds} manifolds, ${counters.contacts} contacts, overflow ${counters.overflow}; overflowing steps ${storage.overflowSteps} (held ${storage.heldSteps})`);
    // Bounds stated before measuring
    assert.equal(counters.overflow, 0);
    assert.equal(outside, 0, 'none escaped the bin');
    // The thinnest pose of any kind keeps its centre of mass above 5 cm (a mallet lying flat: 3 cm handle, rock 15 cm)
    assert.ok(lowest > 0.02, `nothing sank into the floor: ${lowest}`);
    assert.ok(moving <= 30, `settled: ${moving} bodies above 2 cm/s`);
  } finally {
    world.destroy();
  }
});
