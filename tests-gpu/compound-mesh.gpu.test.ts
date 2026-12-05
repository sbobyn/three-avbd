// Compounds against static meshes and heightfields on the GPU (STE-3343 WC-10 slice 3, docs/WORLD_COLLIDERS_DESIGN.md §3),
// through World.addCompound, addStaticMesh and addHeightfield. The reference has no meshes, so a child is checked against
// the body of its shape, whose mesh and heightfield contacts WC-4 to WC-8 validated:
//   - a one-child compound (box, capsule, sphere) dropped onto a bumpy mesh and the same heightfield takes the body's
//     contacts (same points, keys compoundMeshKey(body key, 0)) and the body's path (warm start included);
//   - L-blocks, dumbbells and chairs poured onto a mesh and a heightfield sink no deeper than onto a box and settle;
//   - a folded triangle key (meshes of 2^17 triangles or more, compound-keys.ts) that passes from one triangle's
//     contact to another's costs no contact: the part still takes the body's contacts and path;
//   - particles land on a compound as on a box, dynamic and fixed (speculative particle contacts);
//   - main's collider fixes reach compound parts: a diagonal capsule part walks by its own box (#201), and L-blocks
//     on smooth terrain get the vertex fallback and identity keys (#216) and rest within #216's bounds;
//   - every compound-mesh variant of geometryContacts compiles.
// Bounds are stated before measuring and hold for the M4 Max only (docs/FINDINGS.md "Compounds on meshes and heightfields").

import assert from 'node:assert/strict';
import { compoundMeshKey, foldTriangle } from '../src/avbd3d/gpu/compound-keys.ts';
import { cookTriangleMesh } from '../src/queries/mesh-cook.ts';
import { heightfieldCorners, heightfieldTriangles, prepareHeightfield, type Heightfield } from '../src/queries/heightfield.ts';
import { makeEmitStagedWGSL, makeGeometryContactsWGSL } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { type Body, type CompoundPart, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { DUMBBELL_PARTS, L_PARTS, turn } from '../tests/helpers/compounds.ts';
import { gridMesh, random } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

const norm = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);
const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** The surface: gentle hills, y up. */
const height = (x: number, z: number) => 0.35 * Math.sin(x / 1.7) * Math.cos(z / 2.3) + 0.05 * Math.sin(3.1 * x + 1.3 * z);
const CELLS = 40;
const CELL = 0.5;
const SIZE = CELLS * CELL;

function addSurface(world: World, kind: 'mesh' | 'heightfield'): Body {
  if (kind === 'mesh') return world.addStaticMesh(gridMesh(CELLS, CELLS, CELL, height, true), { friction: 0.6 })!;
  const n = CELLS + 1;
  const heights = new Float64Array(n * n);
  // Row i along z, column j along x, centred: the grid mesh's vertices
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) heights[i * n + j] = height((j - CELLS / 2) * CELL, (i - CELLS / 2) * CELL);
  return world.addHeightfield({ heights, rows: n, columns: n, size: [SIZE, SIZE], friction: 0.6 })!;
}

const tilt: Quat = (() => {
  const a = 0.6, u = [0.3, 0.2, 0.93];
  const l = Math.hypot(...u);
  return [(u[0] / l) * Math.sin(a / 2), (u[1] / l) * Math.sin(a / 2), (u[2] / l) * Math.sin(a / 2), Math.cos(a / 2)];
})();

gpuTest('a one-child compound on a mesh and a heightfield takes the contacts and the path of the body of its shape', async (device) => {
  const report: string[] = [];
  const shapes: [string, CompoundPart, (w: World, o: { position: Vec3; rotation: Quat; velocity: Vec3 }) => Body][] = [
    ['box', { shape: 'box', size: [0.4, 0.25, 0.3] }, (w, o) => w.addBox({ size: [0.4, 0.25, 0.3], density: 300, friction: 0.5, ...o })!],
    ['capsule', { shape: 'capsule', radius: 0.125, halfLength: 0.25 }, (w, o) => w.addCapsule({ radius: 0.125, halfLength: 0.25, density: 300, friction: 0.5, ...o })!],
    ['sphere', { shape: 'sphere', radius: 0.2 }, (w, o) => w.addSphere({ radius: 0.2, density: 300, friction: 0.5, ...o })!],
  ];
  for (const surface of ['mesh', 'heightfield'] as const) {
    for (const [name, part, plain] of shapes) {
      const pose = { position: [1.3, 1.2, -0.7] as Vec3, rotation: name === 'sphere' ? [0, 0, 0, 1] as Quat : tilt, velocity: [1.5, -1, 0.5] as Vec3 };
      const worlds = await Promise.all([World.create({ device, maxBodies: 8 }), World.create({ device, maxBodies: 8 })]);
      try {
        worlds.forEach((w) => addSurface(w, surface));
        const body = plain(worlds[0], pose);
        const compound = worlds[1].addCompound({ parts: [part], density: 300, friction: 0.5, ...pose })!;
        let firstContact = -1;
        let worst = 0;
        let worstKey = 0;
        for (let step = 0; step < 180; step++) {
          worlds.forEach((w) => w.step());
          if (firstContact < 0 || step < firstContact + 3) {
            const [a, b] = await Promise.all(worlds.map((w) => w.solver.readContactList()));
            if (a.length && firstContact < 0) firstContact = step;
            // Contact for contact: the same points, the child's key
            assert.equal(b.length, a.length, `${surface} ${name}, step ${step}: contact count`);
            for (const c of a) {
              const twin = b.find((k) => k.feature === compoundMeshKey(c.feature, 0));
              assert.ok(twin, `${surface} ${name}, step ${step}: key ${c.feature.toString(16)} not found (${b.map((k) => k.feature.toString(16))})`);
              worstKey = Math.max(worstKey, dist(twin.rA, c.rA), dist(twin.rB, c.rB));
            }
          }
          if (step % 10 === 9) {
            await Promise.all(worlds.map((w) => w.read()));
            worst = Math.max(worst, dist(body.position, compound.position));
          }
        }
        assert.ok(firstContact >= 0, `${surface} ${name}: it landed`);
        report.push(`${surface} ${name}: first contact at step ${firstContact}, contact points within ${worstKey.toExponential(2)} m, path within ${worst.toExponential(2)} m over 3 s (at rest at y ${compound.position[1].toFixed(3)})`);
        // Bounds stated before measuring: contacts 1e-5 m (f32 round-off of the child's pose), paths 1 mm over 3 s
        assert.ok(worstKey < 1e-5, `${surface} ${name}: contact points ${worstKey}`);
        assert.ok(worst < 1e-3, `${surface} ${name}: path ${worst}`);
      } finally {
        worlds.forEach((w) => w.destroy());
      }
    }
  }
  console.log(report.join('\n'));
});

/**
 * A flat 2 m quad at y 0 whose two triangles the cook (src/queries/mesh-cook.ts, BVH leaf order) puts at ids 262,134 and
 * 393,205, which both fold to 131,063 (compound-keys.ts), among 524,270 filler triangles in two far clusters 30 m below:
 * the root split falls between the quad's triangles, and the shifts put them at the end and the start of subtrees.
 */
function foldingMesh(): { positions: Float64Array; indices: Uint32Array } {
  const n = 4 * 65534 - 1;
  const positions: number[] = [-1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1];
  const indices: number[] = [0, 3, 1, 1, 3, 2];
  const add = (x: number, z: number) => {
    const b = positions.length / 3;
    positions.push(x, -30, z, x + 1, -30, z, x, -30, z + 1);
    indices.push(b, b + 2, b + 1);
  };
  for (let k = 0; k < n; k++) add(-5000 - (k % 7) * 2, -4001 + (8000 * k) / n);
  for (let k = 0; k < n; k++) add(5000 + (k % 7) * 2, -5000 + (8000 * k) / n);
  return { positions: Float64Array.from(positions), indices: Uint32Array.from(indices) };
}

gpuTest('a folded triangle key passing from one triangle to the other costs no contact: a spinning part follows the box body', async (device) => {
  const mesh = foldingMesh();
  // The construction: the quad's cooked ids fold together (both 2^17 or more)
  const cooked = cookTriangleMesh(mesh);
  const quad = [0, 1].map((s) => cooked.sourceTriangle.indexOf(s));
  assert.ok(quad.every((t) => t >= 2 ** 17) && foldTriangle(quad[0]) === foldTriangle(quad[1]) && quad[0] !== quad[1], `cooked ids ${quad}`);
  const worlds = await Promise.all([World.create({ device, maxBodies: 4 }), World.create({ device, maxBodies: 4 })]);
  try {
    worlds.forEach((w) => w.addStaticMesh(mesh, { friction: 0.6 }));
    // A box spinning on the quad's centre: its corners, keyed by vertex (#216, polyTriKey), sweep across the diagonal
    // from one triangle to the other, so their folded keys pass between them. (Before #216 keys followed clip indices:
    // the scene was a box landing across the diagonal, docs/FINDINGS.md "Compounds on meshes and heightfields".)
    const pose = { position: [0, 0.1 - MARGIN, 0] as Vec3, rotation: [0, 0, 0, 1] as Quat, velocity: [0, 0, 0] as Vec3, angularVelocity: [0, 3, 0] as Vec3 };
    const friction = 0.1;
    const body = worlds[0].addBox({ size: [0.8, 0.2, 0.6], density: 300, friction, ...pose })!;
    const compound = worlds[1].addCompound({ parts: [{ shape: 'box', size: [0.8, 0.2, 0.6] }], density: 300, friction, ...pose })!;
    // A folded key whose triangle changed from one step to the next (the body's raw keys say which triangle)
    let passed = 0;
    let repeated = 0;
    let previous = new Map<number, number>();
    const sticking = [0, 0];
    let worstPoint = 0;
    let worst = 0;
    for (let step = 0; step < 120; step++) {
      worlds.forEach((w) => w.step());
      const [a, b] = await Promise.all(worlds.map((w) => w.solver.readContactList()));
      assert.equal(b.length, a.length, `step ${step}: contact count`);
      const current = new Map<number, number>();
      for (const c of a) {
        const key = compoundMeshKey(c.feature, 0);
        if (current.has(key)) repeated++;
        current.set(key, c.feature);
        if (previous.has(key) && previous.get(key) !== c.feature) passed++;
        const twin = b.find((k) => k.feature === key);
        assert.ok(twin, `step ${step}: key ${key.toString(16)} not found`);
        worstPoint = Math.max(worstPoint, dist(twin.rA, c.rA), dist(twin.rB, c.rB));
      }
      previous = current;
      sticking[0] += a.filter((c) => c.stick).length;
      sticking[1] += b.filter((c) => c.stick).length;
      await Promise.all(worlds.map((w) => w.read()));
      worst = Math.max(worst, dist(body.position, compound.position));
    }
    console.log(`folded keys (triangles ${quad.join(' and ')}, both folding to ${foldTriangle(quad[0])}): ${passed} passed from one triangle to the other between steps, ${repeated} repeated within a step; sticking contacts ${sticking[1]} (the body ${sticking[0]}); contact points within ${worstPoint.toExponential(2)} m, path within ${worst.toExponential(2)} m of the box body over 2 s`);
    // The construction holds: a key passed between the triangles
    assert.ok(passed > 0, 'no key passed between the triangles');
    // Bounds stated before measuring: as test 1 (points 1e-5 m, path 1 mm over 2 s)
    assert.ok(worstPoint < 1e-5, `contact points ${worstPoint}`);
    assert.ok(worst < 1e-3, `path ${worst}`);
  } finally {
    worlds.forEach((w) => w.destroy());
  }
});

/** A chair: seat, back and four capsule legs (5 parts reach the ground at once when it stands). */
const CHAIR: CompoundPart[] = [
  { shape: 'box', size: [0.45, 0.05, 0.45], position: [0, 0.45, 0] },
  { shape: 'box', size: [0.45, 0.45, 0.05], position: [0, 0.7, -0.2] },
  ...[[-0.18, -0.18], [0.18, -0.18], [-0.18, 0.18], [0.18, 0.18]].map(([x, z]) => ({ shape: 'capsule', radius: 0.025, halfLength: 0.2, position: [x, 0.22, z] }) as CompoundPart),
];

/** The lowest point of any of a compound's parts above the ground below it (`ground` 0: flat), sampled (box corners, 26 points round each end sphere and along a capsule). */
function clearance(body: Body, ground: (x: number, z: number) => number): number {
  let low = Infinity;
  for (const c of body.compound!.shape.children) {
    const [x, y, z] = c.size;
    const points: number[][] = [];
    if (c.shape === 'box') {
      for (let k = 0; k < 8; k++) points.push([(k & 1 ? 0.5 : -0.5) * x, (k & 2 ? 0.5 : -0.5) * y, (k & 4 ? 0.5 : -0.5) * z]);
    } else {
      const r = x / 2, h = Math.max(y / 2 - r, 0);
      for (let s = -1; s <= 1; s += 0.25) {
        for (let k = 0; k < 27; k++) {
          const d = [(k % 3) - 1, (Math.floor(k / 3) % 3) - 1, Math.floor(k / 9) - 1];
          const l = Math.hypot(d[0], d[1], d[2]) || 1;
          points.push([(d[0] / l) * r, s * h + (d[1] / l) * r, (d[2] / l) * r]);
        }
      }
    }
    for (const p of points) {
      const inBody = turn(c.rotation as unknown as number[], p).map((v, i) => v + c.position[i]);
      const w = turn(body.rotation as unknown as number[], inBody).map((v, i) => v + body.position[i]);
      low = Math.min(low, w[1] - ground(w[0], w[2]));
    }
  }
  return low;
}

gpuTest('L-blocks, dumbbells and chairs poured onto a mesh and onto a heightfield sink no deeper than onto a box and settle', async (device) => {
  const report: string[] = [];
  const results: Record<string, { peak: number; final: number }> = {};
  for (const surface of ['box', 'mesh', 'heightfield'] as const) {
    const world = await World.create({ device, maxBodies: 512 });
    try {
      // The baseline: a fixed box's top at y 0 (compound against box, slice 2)
      if (surface === 'box') world.addBox({ size: [SIZE, 1, SIZE], position: [0, -0.5, 0], fixed: true, friction: 0.6 });
      else addSurface(world, surface);
      const ground = surface === 'box' ? () => 0 : height;
      // Walls keep them on the surface
      for (const [x, z, sx, sz] of [[6.5, 0, 1, 14], [-6.5, 0, 1, 14], [0, 6.5, 14, 1], [0, -6.5, 14, 1]]) world.addBox({ size: [sx, 6, sz], position: [x, 2, z], fixed: true });
      let seed = 41;
      const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
      const bodies: Body[] = [];
      for (let k = 0; k < 300; k++) {
        const position: Vec3 = [(k % 10) - 4.5 + (rand() - 0.5) * 0.2, 1.2 + Math.floor(k / 100) * 1.4, (Math.floor(k / 10) % 10) - 4.5 + (rand() - 0.5) * 0.2];
        const u = [rand() - 0.5, rand() - 0.5, rand() - 0.5];
        const l = Math.hypot(...u);
        const a = rand() * Math.PI;
        const rotation: Quat = [(u[0] / l) * Math.sin(a / 2), (u[1] / l) * Math.sin(a / 2), (u[2] / l) * Math.sin(a / 2), Math.cos(a / 2)];
        bodies.push(world.addCompound({ parts: [...[L_PARTS, DUMBBELL_PARTS, CHAIR][k % 3]], position, rotation, density: 500 })!);
      }
      let peak = Infinity;
      let final = Infinity;
      for (let r = 0; r < 36; r++) {
        for (let k = 0; k < 10; k++) world.step();
        await world.read();
        final = Math.min(...bodies.map((b) => clearance(b, ground)));
        peak = Math.min(peak, final);
      }
      results[surface] = { peak, final };
      const moving = bodies.filter((b) => norm(b.velocity) > 0.05).length;
      const fastest = Math.max(...bodies.map((b) => norm(b.velocity)));
      const finite = bodies.every((b) => [...b.position, ...b.rotation, ...b.velocity].every(Number.isFinite));
      const counters = await world.solver.readCounters();
      const storage = await world.readContactStorage();
      report.push(`${surface}: 300 compounds after 6 s (a read every 10 steps): deepest part ${(-peak).toFixed(4)} m into the ground while landing, ${(-final).toFixed(4)} m at the end; ${moving} above 5 cm/s, fastest ${fastest.toFixed(3)} m/s; ${counters.manifolds} manifolds, ${counters.contacts} contacts, overflow ${counters.overflow}, truncated ${counters.geometryTruncated}; overflowing steps ${storage.overflowSteps} (held ${storage.heldSteps})`);
      // Bounds stated before measuring
      assert.ok(finite, `${surface}: finite`);
      assert.equal(counters.overflow, 0, `${surface}: overflow`);
      // Settled: dumbbells roll on hills (no rolling resistance), so a tenth may still move
      assert.ok(moving <= 30, `${surface}: ${moving} moving`);
    } finally {
      world.destroy();
    }
  }
  console.log(report.join('\n'));
  // A pile pressed by the layers landing on it sinks deep for a moment on any ground (plain bodies too) and recovers
  // over seconds; on a mesh or heightfield no deeper than on the box (plus 3 cm: the triangles cut the smooth hills
  // the depth is measured from by up to about 2 cm), and at most 5 cm in at the end
  for (const surface of ['mesh', 'heightfield']) {
    assert.ok(results[surface].peak > results.box.peak - 0.03, `${surface}: ${results[surface].peak} m deep, the box ${results.box.peak}`);
    assert.ok(results[surface].final > -0.05, `${surface}: ${results[surface].final} m deep at the end`);
  }
});

/** How far a sphere (centre p, radius r) is inside a body's parts (a compound's, or a box as one part; 0: outside them all). */
function inside(body: Body, p: ArrayLike<number>, r: number): number {
  const conj = (q: ArrayLike<number>) => [-q[0], -q[1], -q[2], q[3]];
  const local = turn(conj(body.rotation), [p[0] - body.position[0], p[1] - body.position[1], p[2] - body.position[2]]);
  const parts = body.compound ? body.compound.shape.children : [{ shape: 'box', position: [0, 0, 0], rotation: [0, 0, 0, 1], size: body.size }];
  let most = 0;
  for (const c of parts) {
    const q = turn(conj(c.rotation), local.map((v, i) => v - c.position[i]));
    let distance: number;
    if (c.shape === 'box') {
      const d = q.map((v, i) => Math.abs(v) - c.size[i] / 2);
      distance = Math.hypot(...d.map((v) => Math.max(v, 0))) + Math.min(Math.max(...d), 0);
    } else {
      const radius = c.size[0] / 2, h = Math.max(c.size[1] / 2 - radius, 0);
      distance = Math.hypot(q[0], q[1] - Math.max(-h, Math.min(h, q[1])), q[2]) - radius;
    }
    most = Math.max(most, r - distance);
  }
  return most;
}

gpuTest('particles land on a compound as on a box (dynamic, and fixed with speculative particle contacts), and rays pass them to it', async (device) => {
  const report: string[] = [];
  for (const fixed of [false, true]) {
    const results: Record<string, { deepest: number; moved: number }> = {};
    // The baseline: a box over the L's footprint, of the L's mass (compound against particles adds nothing of its own)
    for (const target of ['box', 'L'] as const) {
      const world = await World.create({ device, maxBodies: 16, maxParticles: 512, ...(fixed ? { particleContactDistance: 0.02 } : {}) });
      try {
        world.addBox({ size: [8, 1, 8], position: [0, -0.5, 0], fixed: true, friction: 0.6 });
        // The L lying flat (its post along z), its parts' frame 0.1 m up: both parts on the ground
        const body = target === 'L'
          ? world.addCompound({ parts: L_PARTS, position: [0, 0.1, 0], density: 500, fixed })!
          : world.addBox({ size: [0.6, 0.2, 0.6], position: [0, 0.1, 0.2], density: 500 * (0.04 / 0.072), fixed })!;
        const start = [...body.position];
        const positions: number[] = [];
        for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) for (let k = 0; k < 6; k++) positions.push(-0.45 + 0.1 * i, 0.5 + 0.11 * k, -0.25 + 0.1 * j);
        const set = world.addParticles({ positions, radius: 0.045, mass: 0.05, friction: 0.5 })!;
        let deepest = 0;
        for (let r = 0; r < 12; r++) {
          for (let k = 0; k < 10; k++) world.step();
          await world.read();
          for (let i = 0; i < set.count; i++) deepest = Math.max(deepest, inside(body, set.positions.subarray(3 * i, 3 * i + 3), set.radius));
        }
        const moved = dist(body.position, start);
        results[target] = { deepest, moved };
        assert.ok([...set.positions, ...body.position].every(Number.isFinite), 'finite');
        const onIt = Array.from({ length: set.count }, (_, i) => set.positions[3 * i + 1]).filter((y) => y > 0.2).length;
        let ray = '';
        if (target === 'L') {
          // A ray down through a particle resting on the L finds the L (rays find rigid bodies only)
          const top = Array.from({ length: set.count }, (_, i) => i).find((i) => set.positions[3 * i + 1] > 0.2 && inside(body, [set.positions[3 * i], 0.15, set.positions[3 * i + 2]], 0) > 0)!;
          const hit = await world.raycast([set.positions[3 * top], 3, set.positions[3 * top + 2]], [0, -1, 0]);
          ray = `; a ray down through a particle on it hits ${hit?.body === body ? 'the L' : String(hit?.body?.shape)}`;
          assert.equal(hit?.body, body);
          assert.ok(onIt > 60, `${fixed}: ${onIt} on the L`);
        }
        report.push(`${fixed ? 'fixed' : 'dynamic'} ${target}${fixed ? ', speculative particles' : ''}: ${set.count} particles after 2 s, ${onIt} above its top, deepest ${deepest.toFixed(4)} m into it, it moved ${moved.toExponential(2)} m${ray}`);
      } finally {
        world.destroy();
      }
    }
    // Bounds stated before measuring: light particles (1/400 of the body's mass) under the layers above sink some
    // centimetres into a box too; into the L at most 1 cm more, and it moves at most 1 cm more than the box
    assert.ok(results.L.deepest < results.box.deepest + 0.01, `${fixed}: ${results.L.deepest} m into the L, ${results.box.deepest} m into the box`);
    assert.ok(results.L.moved < results.box.moved + 0.01, `${fixed}: the L moved ${results.L.moved} m, the box ${results.box.moved} m`);
  }
  console.log(report.join('\n'));
});

// --- Main's collider fixes reach compound parts (#201, #216, 2026-12-04) ----------------------------------------------

const MARGIN = 0.01;
const yawQ = (a: number): Quat => [0, Math.sin(a / 2), 0, Math.cos(a / 2)];
const qmulQ = (a: number[], b: number[]): Quat => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];

gpuTest('a diagonal capsule part on 0.2 m cells is walked by its own box (#201): no pair past the triangle cap', async (device) => {
  // 2 m capsule parts (radius 3 cm) turned 45° in their compound's frame, with a small sphere part at the centre, on a
  // floor of 0.2 m cells: the part's axis-aligned box holds well over 64 triangles, its own box far fewer
  const cell = 0.2;
  const g = gridMesh(40, 40, cell, () => 0, true);
  const turnPart = qmulQ(yawQ(Math.PI / 4), [0, 0, Math.sin(Math.PI / 4), Math.cos(Math.PI / 4)]);
  const parts: CompoundPart[] = [{ shape: 'capsule', radius: 0.03, halfLength: 0.97, rotation: turnPart }, { shape: 'sphere', radius: 0.03 }];
  const world = await World.create({ device, maxBodies: 16 });
  try {
    world.addStaticMesh(g, { friction: 0.6 });
    const bodies: Body[] = [];
    for (let k = 0; k < 8; k++) bodies.push(world.addCompound({ parts, position: [-2.5 + 0.7 * k, 0.03 - MARGIN, -1 + 0.13 * k], density: 500 })!);
    // CPU: triangles whose boxes meet the capsule part's axis-aligned box (half extents 0.97 cos 45° + 0.03 in x and z)
    const reach = 0.97 * Math.SQRT1_2 + 0.03;
    const p = bodies[0].position;
    let candidates = 0;
    for (let t = 0; t < g.indices.length / 3; t++) {
      const v = [0, 1, 2].map((k) => g.indices[3 * t + k]);
      const xs = v.map((i) => g.positions[3 * i]), zs = v.map((i) => g.positions[3 * i + 2]);
      if (Math.min(...xs) <= p[0] + reach && Math.max(...xs) >= p[0] - reach && Math.min(...zs) <= p[2] + reach && Math.max(...zs) >= p[2] - reach) candidates++;
    }
    for (let k = 0; k < 30; k++) world.step();
    const c = await world.solver.readCounters();
    await world.read();
    const lowest = Math.min(...bodies.map((b) => b.position[1]));
    console.log(`diagonal capsule parts on ${cell} m cells: ${candidates} triangles in a part's axis-aligned box; cap bit ${(c.geometryTruncated ?? 0) & 1}, ${c.contacts} contacts, lowest centre ${lowest.toFixed(4)} m after 30 steps`);
    // Bounds stated before measuring: the axis-aligned box is over the cap, the GPU reports no pair past it, and the
    // parts lie on the floor (centres within 1 cm of their 2 cm rest height)
    assert.ok(candidates > 64, `${candidates} candidates`);
    assert.equal((c.geometryTruncated ?? 0) & 1, 0, 'a pair past the triangle cap');
    assert.ok(c.contacts >= 8, `${c.contacts} contacts`);
    assert.ok(Math.abs(lowest - 0.02) < 0.01, `lowest ${lowest}`);
  } finally {
    world.destroy();
  }
});

/** Heights on a rows × columns grid of `size` (as tests-gpu/heightfield-box-hull.gpu.test.ts grid). */
function smoothGrid(rows: number, size: number, height: (x: number, z: number) => number): number[] {
  return Array.from({ length: rows * rows }, (_, s) => height((s % rows / (rows - 1) - 0.5) * size, (Math.floor(s / rows) / (rows - 1) - 0.5) * size));
}

/** Local y of a heightfield's surface under (x, z), or null off the grid (as heightfield-box-hull.gpu.test.ts surfaceY). */
function surfaceUnder(hf: Heightfield, x: number, z: number): number | null {
  const u = (x - hf.xs[0]) / hf.cell[0], v = (z - hf.zs[0]) / hf.cell[1];
  if (u < 0 || v < 0 || u > hf.columns - 1 || v > hf.rows - 1) return null;
  const j = Math.min(Math.floor(u), hf.columns - 2), i = Math.min(Math.floor(v), hf.rows - 2);
  const t = 2 * (i * (hf.columns - 1) + j) + (u - j >= v - i ? 0 : 1);
  const [a, b, c] = heightfieldCorners(hf, t).map(([ci, cj]) => [hf.xs[cj], hf.local[ci * hf.columns + cj], hf.zs[ci]]);
  const e = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], f = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const n = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]];
  return a[1] - (n[0] * (x - a[0]) + n[2] * (z - a[2])) / n[1];
}

gpuTest('L-blocks of boxes on smooth terrain (#216: vertex fallback, identity keys) are not lost and rest within its bounds, on a heightfield and as a mesh', async (device) => {
  // #216's terrain (every edge inactive: 257² samples, 0.5 m cells over 128 m) and its bounds; 576 L-blocks, one per
  // 5 m square, dropped 0.6-1.6 m turned at random. The steps wait for the GPU every 10, so storage grows as the drop
  // needs it; until 2026-12-04 the 100-step blocks never waited, each World held 167 of its 600 steps, and "at 10 s" was
  // about 7.2 s simulated (STE-3746)
  const rows = 257, size = 128;
  const heights = smoothGrid(rows, size, (x, z) => 2 * Math.sin(x / 9) * Math.cos(z / 13) + 0.3 * Math.sin(x / 1.7 + z / 2.3));
  const hf = prepareHeightfield({ heights, rows, columns: rows, size: [size, size] });
  const rand = random(11);
  const side = 24, span = 120;
  const drops = Array.from({ length: side * side }, (_, k) => {
    const x = -span / 2 + span * ((k % side) + 0.2 + 0.6 * rand()) / side, z = -span / 2 + span * (Math.floor(k / side) + 0.2 + 0.6 * rand()) / side;
    const u = [rand() - 0.5, rand() - 0.5, rand() - 0.5];
    const l = Math.hypot(...u), a = Math.PI * rand();
    const rotation: Quat = [(u[0] / l) * Math.sin(a / 2), (u[1] / l) * Math.sin(a / 2), (u[2] / l) * Math.sin(a / 2), Math.cos(a / 2)];
    return { x, z, up: 0.6 + rand(), rotation, velocity: [rand() - 0.5, 0, rand() - 0.5] as Vec3 };
  });
  for (const as of ['heightfield', 'mesh'] as const) {
    const world = await World.create({ device, maxBodies: drops.length + 4 });
    try {
      if (as === 'heightfield') world.addHeightfield({ heights, rows, columns: rows, size: [size, size], friction: 0.5 });
      else world.addStaticMesh(heightfieldTriangles(hf), { friction: 0.5 });
      const bodies = drops.map((d) => world.addCompound({ parts: L_PARTS, position: [d.x, surfaceUnder(hf, d.x, d.z)! + hf.center[1] + d.up, d.z], rotation: d.rotation, velocity: d.velocity, density: 500, friction: 0.5 })!);
      const lost = new Set<number>();
      for (let r = 0; r < 6; r++) {
        for (let k = 1; k <= 100; k++) {
          world.step();
          if (k % 10 === 0) await device.queue.onSubmittedWorkDone();
        }
        await world.read();
        bodies.forEach((b, i) => {
          const [x, y, z] = b.position;
          const s = surfaceUnder(hf, x, z);
          if (![x, y, z].every(Number.isFinite) || (s !== null && y - hf.center[1] < s - 0.1)) lost.add(i);
        });
      }
      // Each body's lowest box corner below the surface under it (vertically), less the margin
      const depths: number[] = [];
      bodies.forEach((b, i) => {
        if (lost.has(i)) return;
        let mine = -Infinity;
        for (const c of b.compound!.shape.children) {
          for (let k = 0; k < 8; k++) {
            const corner = turn(c.rotation as unknown as number[], [(k & 1 ? 0.5 : -0.5) * c.size[0], (k & 2 ? 0.5 : -0.5) * c.size[1], (k & 4 ? 0.5 : -0.5) * c.size[2]]).map((v, n) => v + c.position[n]);
            const w = turn(b.rotation as unknown as number[], corner).map((v, n) => v + b.position[n]);
            const under = surfaceUnder(hf, w[0], w[2]);
            if (under !== null) mine = Math.max(mine, under - (w[1] - hf.center[1]) - MARGIN);
          }
        }
        if (mine > -Infinity) depths.push(mine);
      });
      depths.sort((a, b) => a - b);
      const at = (f: number) => depths[Math.min(depths.length - 1, Math.floor(f * depths.length))];
      const c = await world.solver.readCounters();
      console.log(`smooth terrain, 576 L-blocks on the ${as}: lost ${lost.size}, past the margin at 10 s: median ${(100 * at(0.5)).toFixed(3)} cm, 99th ${(100 * at(0.99)).toFixed(3)} cm, deepest ${(100 * at(1)).toFixed(3)} cm; overflow ${c.overflow}, truncated ${c.geometryTruncated}`);
      // Bounds stated before measuring, #216's: none lost; the 99th percentile within 0.5 cm past the margin and the
      // deepest within 2 cm; no overflow, no pair past the triangle cap and no walk cut short (slot merges allowed)
      assert.equal(lost.size, 0, `${as}: lost`);
      assert.ok(at(0.99) < 0.005, `${as}: 99th percentile ${at(0.99)} m`);
      assert.ok(at(1) < 0.02, `${as}: deepest ${at(1)} m`);
      assert.equal(c.overflow, 0, `${as}: overflow`);
      assert.equal((c.geometryTruncated ?? 0) & ~2, 0, `${as}: truncated`);
    } finally {
      world.destroy();
    }
  }
});

gpuTest('the compound-mesh variants of geometryContacts compile, and emitStaged\'s', async (device) => {
  const codes: [string, string][] = [['emitStaged', makeEmitStagedWGSL(true)]];
  for (let k = 0; k < 16; k++) {
    const [capsules, heightfields, boxes, hulls] = [k & 1, k & 2, k & 4, k & 8].map(Boolean);
    codes.push([`geometryContacts ${k.toString(2)}`, makeGeometryContactsWGSL(capsules, heightfields, boxes, hulls, true, true)]);
  }
  for (const [name, code] of codes) {
    const info = await device.createShaderModule({ code }).getCompilationInfo();
    assert.deepEqual(info.messages.filter((m) => m.type === 'error').map((m) => `${m.lineNum}: ${m.message}`), [], name);
  }
});
