// Cloth through the public World API (D3-1, 2026-12-03, STE-3653, docs/CLOTH_DESIGN.md §5), headless
// on Dawn: a plane built by `addCloth` against the same sheet built by hand with `addParticles` and
// `addDistanceConstraints` (bit for bit after stepping), painted stiffness and pin weights in motion,
// cloth pinned to a skeleton's skin through the weld map of a mesh with a UV seam (against Three.js's
// own skinning), and a ClothMesh's geometry, attributes and shader nodes (never rendered here: no
// browser; its normals are checked on the CPU against the same formula).

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { ClothMesh, World } from '../src/lib/index.ts';
import { CLOTH_ATTRIBUTES } from '../src/lib/mesh.ts';
import { oneRings, RING, ringNormals } from '../src/lib/cloth-topology.ts';
import { makeSkeleton, skinnedVertex } from '../tests/helpers/skeleton.ts';
import { gpuTest } from './device.ts';

const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const at = (a: ArrayLike<number>, i: number): [number, number, number] => [a[3 * i], a[3 * i + 1], a[3 * i + 2]];

/** An independent topology of an indexed mesh: edges by first appearance (smaller index first) and the bend pairs of interior edges. */
function reference(index: ArrayLike<number>) {
  const edges: [number, number][] = [];
  const seen = new Map<string, { edge: number; opposite: number[] }>();
  for (let t = 0; t < index.length; t += 3) {
    for (let s = 0; s < 3; s++) {
      const [u, v, o] = [index[t + s], index[t + ((s + 1) % 3)], index[t + ((s + 2) % 3)]];
      const key = `${Math.min(u, v)},${Math.max(u, v)}`;
      let entry = seen.get(key);
      if (!entry) {
        entry = { edge: edges.length, opposite: [] };
        seen.set(key, entry);
        edges.push([Math.min(u, v), Math.max(u, v)]);
      }
      entry.opposite.push(o);
    }
  }
  const bends: [number, number][] = [];
  for (const { opposite } of [...seen.values()].sort((a, b) => a.edge - b.edge)) {
    if (opposite.length === 2) bends.push([Math.min(...opposite), Math.max(...opposite)]);
  }
  return { edges, bends };
}

gpuTest('cloth: a plane built by addCloth is bit for bit the sheet built by hand with addParticles and addDistanceConstraints, after 90 steps with a floor', async (device) => {
  const grid = new THREE.PlaneGeometry(1, 1, 11, 11); // in the x-y plane, y up
  const matrix = new THREE.Matrix4().makeRotationX(-Math.PI / 2).setPosition(0, 1, 0); // flat, 1 m up
  const options = { matrix, stretch: 2e4, bend: 400, density: 0.5, thickness: 0.02, friction: 0.4, pins: [0, 11] };
  const world = await World.create({ device, maxBodies: 8, maxParticles: 1024, gravity: [0, -9.81, 0], iterations: 10 });
  world.addBox({ size: [4, 0.2, 4], position: [0, -0.1, 0], fixed: true });
  const cloth = world.addCloth(grid, options)!;
  for (let k = 0; k < 90; k++) world.step();
  await world.read();
  // The reference topology, derived independently of the library's
  const { edges, bends } = reference(grid.index!.array);
  const handWorld = await World.create({ device, maxBodies: 8, maxParticles: 1024, gravity: [0, -9.81, 0], iterations: 10 });
  handWorld.addBox({ size: [4, 0.2, 4], position: [0, -0.1, 0], fixed: true });
  // By hand: positions as the matrix puts them, masses as a third of each triangle's area, edges then cross springs
  const source = grid.getAttribute('position');
  const positions: number[] = [];
  const v = new THREE.Vector3();
  for (let i = 0; i < source.count; i++) positions.push(...v.fromBufferAttribute(source, i).applyMatrix4(matrix).toArray());
  const area = new Float64Array(source.count);
  const index = grid.index!.array;
  for (let t = 0; t < index.length; t += 3) {
    const [a, b, c] = [index[t], index[t + 1], index[t + 2]];
    const ab = [0, 1, 2].map((k) => positions[3 * b + k] - positions[3 * a + k]);
    const ac = [0, 1, 2].map((k) => positions[3 * c + k] - positions[3 * a + k]);
    const tri = Math.hypot(ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]) / 2;
    for (const k of [a, b, c]) area[k] += tri / 3;
  }
  const masses = Float32Array.from(area, (a) => 0.5 * a);
  const hand = handWorld.addParticles({ positions, masses, radius: 0.02, friction: 0.4 })!;
  hand.pin(0);
  hand.pin(11);
  handWorld.addDistanceConstraints(hand, edges.flat(), { stiffness: 2e4 });
  handWorld.addDistanceConstraints(hand, bends.flat(), { stiffness: 400 });
  for (let k = 0; k < 90; k++) handWorld.step();
  await handWorld.read();
  // The library's own topology is the reference's, and its masses the hand-built ones
  assert.deepEqual([...cloth.topology.edges], edges.flat());
  assert.deepEqual([...cloth.topology.bendPairs], bends.flat());
  assert.deepEqual(cloth.set.masses, masses, 'masses: a third of each adjacent triangle, times the density');
  assert.equal(cloth.set.isPinned(0) && cloth.set.isPinned(11), true);
  const a = cloth.set;
  assert.deepEqual(a.positions, hand.positions, 'positions identical to the bit');
  assert.deepEqual(a.velocities, hand.velocities, 'velocities identical to the bit');
  // It moved: the sheet sagged from the two pinned corners and rests on or above the floor
  const lowest = Math.min(...Array.from({ length: 144 }, (_, i) => a.positions[3 * i + 1]));
  const spread = Math.max(...Array.from({ length: 144 }, (_, i) => a.positions[3 * i + 1])) - lowest;
  console.log(`cloth equivalence: 144 particles, ${edges.length} edges + ${bends.length} cross springs, 90 steps: identical; sheet spans ${spread.toFixed(3)} m in height, lowest ${lowest.toFixed(3)} m`);
  assert.ok(spread > 0.2, 'it fell and bent');
  assert.ok(a.positions.every(Number.isFinite));
  world.destroy();
  handWorld.destroy();
});

gpuTest('cloth: a plane built by addCloth with strainLimit 0.02 is bit for bit the hand-built sheet with the limit on its edges, and the limit acts', async (device) => {
  // STE-3653 D3-2 follow-up. Bound (stated before measuring): identical positions and velocities after
  // 120 steps; the largest edge strain with the limit below the same cloth's without it.
  const grid = new THREE.PlaneGeometry(1, 1, 11, 11);
  const matrix = new THREE.Matrix4().makeRotationX(-Math.PI / 2).setPosition(0, 1, 0);
  const base = { matrix, stretch: 2e3, bend: 200, density: 2, thickness: 0.02, friction: 0.4, pins: [0, 11] };
  const create = () => World.create({ device, maxBodies: 4, maxParticles: 1024, gravity: [0, -9.81, 0], iterations: 10 });
  const run = async (strainLimit: number) => {
    const world = await create();
    const cloth = world.addCloth(grid, { ...base, ...(strainLimit ? { strainLimit } : {}) })!;
    for (let k = 0; k < 120; k++) world.step();
    await world.read();
    return { world, cloth };
  };
  const limited = await run(0.02);
  const free = await run(0);
  const { edges, bends } = reference(grid.index!.array);
  const handWorld = await create();
  const source = grid.getAttribute('position');
  const positions: number[] = [];
  const v = new THREE.Vector3();
  for (let i = 0; i < source.count; i++) positions.push(...v.fromBufferAttribute(source, i).applyMatrix4(matrix).toArray());
  const hand = handWorld.addParticles({ positions, masses: limited.cloth.set.masses, radius: 0.02, friction: 0.4 })!;
  hand.pin(0);
  hand.pin(11);
  handWorld.addDistanceConstraints(hand, edges.flat(), { stiffness: 2e3, strainLimit: 0.02 });
  handWorld.addDistanceConstraints(hand, bends.flat(), { stiffness: 200 });
  for (let k = 0; k < 120; k++) handWorld.step();
  await handWorld.read();
  assert.deepEqual(limited.cloth.set.positions, hand.positions, 'positions identical to the bit');
  assert.deepEqual(limited.cloth.set.velocities, hand.velocities, 'velocities identical to the bit');
  const strain = (p: Float32Array) => {
    let worst = 0;
    for (let e = 0; e < edges.length; e++) {
      const [a, b] = edges[e];
      const rest = dist(at(positions, a), at(positions, b));
      worst = Math.max(worst, dist(at(p, a), at(p, b)) / rest - 1);
    }
    return worst;
  };
  const [withLimit, without] = [strain(limited.cloth.set.positions), strain(free.cloth.set.positions)];
  console.log(`cloth strain limit: identical to the hand-built sheet after 120 steps; largest edge strain ${(100 * withLimit).toFixed(2)}% with the limit, ${(100 * without).toFixed(2)}% without`);
  assert.ok(withLimit < without, 'the limit acted');
  assert.ok(limited.cloth.set.positions.every(Number.isFinite));
  for (const w of [limited.world, free.world, handWorld]) w.destroy();
});

gpuTest('cloth: painted stiffness changes how far a hanging sheet stretches, and pin weights pin and soft-follow', async (device) => {
  // A 2 m × 0.5 m strip hung by its top row, left half soft (0.05 of the stiffness), right half stiff
  const run = async (stiffnessOf: (i: number, j: number) => number) => {
    const world = await World.create({ device, maxBodies: 2, maxParticles: 512, gravity: [0, -9.81, 0], iterations: 20 });
    const g = new THREE.PlaneGeometry(2, 0.5, 20, 5);
    const stiff = Float32Array.from({ length: 21 * 6 }, (_, v) => stiffnessOf(v % 21, Math.floor(v / 21)));
    const pins = Array.from({ length: 21 }, (_, i) => i);
    const cloth = world.addCloth(g, { stretch: 1e3, density: 2, thickness: 0.01, paint: { stiffness: stiff }, pins, stiffnessLevels: 4 })!;
    // The strip is vertical in the x-y plane; hung from y = 0.25 (its own top row)
    for (let k = 0; k < 600; k++) world.step();
    await world.read();
    const p = cloth.set.positions;
    // Mean vertical extension of the columns on each side (their first row to last, against 0.5 m)
    const side = (cols: number[]) => cols.reduce((sum, i) => sum + (p[3 * (5 * 21 + i) + 1] - p[3 * i + 1]), 0) / cols.length;
    const left = -side([2, 3, 4, 5, 6]) - 0.5;
    const right = -side([14, 15, 16, 17, 18]) - 0.5;
    world.destroy();
    return { left, right, finite: p.every(Number.isFinite) };
  };
  const painted = await run((i) => (i <= 10 ? 0.05 : 1));
  const uniform = await run(() => 1);
  console.log(`painted stiffness: left half 0.05× extends ${painted.left.toFixed(4)} m, right half 1× ${painted.right.toFixed(4)} m; uniform: ${uniform.left.toFixed(4)} and ${uniform.right.toFixed(4)} m`);
  assert.ok(painted.finite && uniform.finite);
  assert.ok(painted.left > 4 * painted.right, 'the soft half stretches several times as far as the stiff half');
  assert.ok(Math.abs(uniform.left - uniform.right) < 0.01, `unpainted: the halves stretch alike (${uniform.left}, ${uniform.right})`);
  assert.ok(Math.abs(painted.right - uniform.right) < 0.03, 'the stiff half is not much changed');

  // Pin weights: 1 pins in place; 0.4 follows softly at 0.4 × followStiffness; 0 is free. A 1 m sheet laid flat, two corners pinned
  const flat = new THREE.Matrix4().makeRotationX(-Math.PI / 2);
  const hold = async (weight: number) => {
    const world = await World.create({ device, maxBodies: 2, maxParticles: 64, gravity: [0, -9.81, 0], iterations: 20 });
    const g = new THREE.PlaneGeometry(1, 1, 5, 5);
    const weights = Float32Array.from({ length: 36 }, (_, v) => (v === 0 ? 1 : v === 5 ? 1 : v === 2 ? weight : 0));
    const cloth = world.addCloth(g, { matrix: flat, paint: { pin: weights }, followStiffness: 5e3, density: 1, thickness: 0.01, bend: 100 })!;
    const start = cloth.set.positions;
    for (let k = 0; k < 240; k++) world.step();
    await world.read();
    const end = cloth.set.positions;
    const out = { corners: Math.max(dist(at(end, 0), at(start, 0)), dist(at(end, 5), at(start, 5))), vertex: dist(at(end, 2), at(start, 2)), centre: dist(at(end, 15), at(start, 15)), attachments: cloth.attachments.map((a) => a.stiffness) };
    world.destroy();
    return out;
  };
  const soft = await hold(0.4);
  const free = await hold(0);
  console.log(`pin weights (1 m sheet flat, corners pinned): corners moved ${soft.corners.toExponential(2)} m; the vertex at weight 0.4 sagged ${soft.vertex.toFixed(4)} m, at weight 0 ${free.vertex.toFixed(4)} m; sheet centre ${soft.centre.toFixed(3)} m`);
  assert.ok(soft.corners < 1e-6 && free.corners < 1e-6, 'pins hold');
  assert.ok(free.vertex > 0.01, 'a free edge vertex sags');
  assert.ok(soft.vertex > 1e-4 && soft.vertex < 0.5 * free.vertex, 'the soft follow holds it, not rigidly');
  assert.deepEqual(soft.attachments, [2000]);
  assert.deepEqual(free.attachments, []);
});

// --- the skeleton path -----------------------------------------------------------------------

/** A mesh around a skeleton's spine (a plane, or a cylinder with a UV seam), skinned by nearest bones at bind. */
function skinnedCloth(s: ReturnType<typeof makeSkeleton>, kind: 'plane' | 'cylinder') {
  const geometry = kind === 'plane' ? new THREE.PlaneGeometry(0.3, 0.5, 6, 8) : new THREE.CylinderGeometry(0.12, 0.12, 0.5, 12, 6, true);
  s.root.updateMatrixWorld(true);
  const toMesh = new THREE.Matrix4().copy(s.root.matrixWorld).invert();
  const bonePositions = s.bones.map((b) => new THREE.Vector3().setFromMatrixPosition(b.matrixWorld).applyMatrix4(toMesh));
  const position = geometry.getAttribute('position');
  const around = bonePositions[3];
  for (let i = 0; i < position.count; i++) {
    const v = new THREE.Vector3().fromBufferAttribute(position, i);
    // Stand it beside the third bone, a little ahead of it
    position.setXYZ(i, around.x + v.x, around.y + v.y + 0.15, around.z + v.z + 0.08);
  }
  const indices: number[] = [];
  const weights: number[] = [];
  for (let i = 0; i < position.count; i++) {
    const v = new THREE.Vector3().fromBufferAttribute(position, i);
    const order = bonePositions.map((p, k) => [p.distanceTo(v), k]).sort((a, b) => a[0] - b[0]);
    const [d0, k0] = order[0];
    const [d1, k1] = order[1];
    const w0 = d1 / (d0 + d1);
    indices.push(k0, k1, 0, 0);
    weights.push(w0, 1 - w0, 0, 0);
  }
  geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(indices, 4));
  geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute(weights, 4));
  const mesh = new THREE.SkinnedMesh(geometry, new THREE.MeshBasicMaterial());
  s.root.add(mesh);
  mesh.bind(s.skeleton);
  return mesh;
}

gpuTest('cloth: pins on a skeleton\'s skin, through the weld map of a plane and of a cylinder with a UV seam, land on Three.js\'s skinned vertices within 1e-5 m', async (device) => {
  const lines: string[] = [];
  for (const kind of ['plane', 'cylinder'] as const) {
    for (const scale of [1, 1.3]) {
      const s = makeSkeleton({ scale });
      const mesh = skinnedCloth(s, kind);
      s.pose(0);
      const count = mesh.geometry.getAttribute('position').count;
      const world = await World.create({ device, maxBodies: 1, maxParticles: count, maxTargets: s.bones.length, dt: 1 / 120 });
      const binding = world.bindSkeleton({ skeleton: s.skeleton })!;
      // The top row (the plane's first row, the cylinder's first ring: seam copies included) pinned, the next row following softly
      const row = kind === 'plane' ? 7 : 13;
      const pins = Array.from({ length: row }, (_, i) => i);
      const soft = Array.from({ length: row }, (_, i) => row + i);
      const pin = new Float32Array(count);
      for (const i of pins) pin[i] = 1;
      for (const i of soft) pin[i] = 0.5;
      const cloth = world.addCloth(mesh.geometry, { matrix: mesh.matrixWorld, paint: { pin }, skin: { binding, mesh }, stretch: 2e4, density: 0.3, thickness: 0.004, followStiffness: 4e3 })!;
      const t = cloth.topology;
      if (kind === 'cylinder') assert.equal(t.particleCount, count - 7, 'the seam welds: 7 rings of 12');
      let pinError = 0;
      let seamError = 0;
      let softError = 0;
      for (let frame = 1; frame <= 60; frame++) {
        s.pose(frame / 30);
        binding.update();
        world.update(1 / 60);
        await world.read();
        const p = cloth.set.positions;
        for (const vtx of pins) {
          const particle = t.renderToParticle[vtx];
          // Every render vertex of a pinned particle, seam copies too, is where Three.js skins it
          pinError = Math.max(pinError, dist(at(p, particle), skinnedVertex(mesh, t.particleVertex[particle])));
          seamError = Math.max(seamError, dist(at(p, particle), skinnedVertex(mesh, vtx)));
        }
        for (const vtx of soft) softError = Math.max(softError, dist(at(p, t.renderToParticle[vtx]), skinnedVertex(mesh, vtx)));
        assert.ok(p.every(Number.isFinite), 'finite');
      }
      lines.push(`${kind}, scale ${scale}: ${t.particleCount} particles from ${count} vertices, pins ${pinError.toExponential(2)} m (${seamError.toExponential(2)} through the seam copies), soft ${softError.toFixed(3)} m`);
      assert.ok(pinError < 1e-5, `${kind} scale ${scale}: pins ${pinError}`);
      assert.ok(seamError < 1e-5, `${kind} scale ${scale}: seam copies ${seamError}`);
      assert.ok(softError < 0.2, `${kind} scale ${scale}: soft follows stay near the skin: ${softError}`);
      assert.equal(cloth.attachments.length, 2);
      world.destroy();
    }
  }
  console.log(lines.join('\n'));
});

// --- ClothMesh -------------------------------------------------------------------------------

// Three's own backend and attribute cache on Dawn (tests-gpu/lib-lifecycle.gpu.test.ts): drawing is outside this headless fixture
const load = (path: string) => import(`three/src/renderers/${path}.js`);
const [{ default: Backend }, { default: Attributes }, { default: Info }] = await Promise.all([load('webgpu/WebGPUBackend'), load('common/Attributes'), load('common/Info')]);
function rendererFor(device: GPUDevice) {
  const backend = new Backend();
  backend.device = device;
  const info = new Info();
  const attributes = new Attributes(backend, info);
  return { backend, attributes, info, renderer: { init: async () => {}, backend, _attributes: attributes, info } as unknown as THREE.WebGPURenderer };
}

/** A render vertex's normal from the mesh's own attributes and the particle positions (the vertex shader's formula, on the CPU). */
function shaderNormal(mesh: ClothMesh, positions: Float32Array, v: number): [number, number, number] {
  const geometry = mesh.geometry;
  const first = mesh.cloth.set.slot(0);
  const slot = (name: string, k: number) => geometry.getAttribute(name).array[k] as number;
  const particle = (s: number) => s - first;
  const read = (s: number) => at(positions, particle(s));
  const own = read(slot(CLOTH_ATTRIBUTES.slot, v));
  const ring: number[] = [];
  for (let k = 0; k < RING; k++) ring.push(slot(k < 4 ? CLOTH_ATTRIBUTES.ring0 : CLOTH_ATTRIBUTES.ring1, 4 * v + (k & 3)));
  let n: [number, number, number] = [0, 0, 0];
  for (let k = 0; k + 1 < RING; k++) {
    const a = read(ring[k]).map((x, i) => x - own[i]);
    const b = read(ring[k + 1]).map((x, i) => x - own[i]);
    n = [n[0] + a[1] * b[2] - a[2] * b[1], n[1] + a[2] * b[0] - a[0] * b[2], n[2] + a[0] * b[1] - a[1] * b[0]];
  }
  const l = Math.hypot(...n);
  return [n[0] / l, n[1] / l, n[2] / l];
}

gpuTest('ClothMesh: the source geometry\'s vertices and triangles, one slot per welded particle, ring attributes, unit consistent normals on flat and curved sheets, two-sided nodes; never rendered here', async (device) => {
  const { renderer, info } = rendererFor(device);
  const world = await World.create({ renderer, maxBodies: 4, maxParticles: 4096 });
  // A flat sheet, a rippled one, a cylinder with a UV seam, a sphere (poles weld), a non-indexed icosahedron, and a mesh with a degenerate triangle
  const flat = new THREE.PlaneGeometry(1, 1, 10, 10);
  const ripple = new THREE.PlaneGeometry(1, 1, 16, 16);
  const rp = ripple.getAttribute('position');
  const rn = ripple.getAttribute('normal');
  for (let i = 0; i < rp.count; i++) {
    const [x, y] = [rp.getX(i), rp.getY(i)];
    rp.setZ(i, 0.1 * Math.sin(6 * x) * Math.cos(5 * y));
    // The surface's own normal, (-z_x, -z_y, 1) normalised
    const n = new THREE.Vector3(-0.6 * Math.cos(6 * x) * Math.cos(5 * y), 0.5 * Math.sin(6 * x) * Math.sin(5 * y), 1).normalize();
    rn.setXYZ(i, n.x, n.y, n.z);
  }
  const cylinder = new THREE.CylinderGeometry(0.4, 0.4, 1, 20, 6, true);
  const sphere = new THREE.SphereGeometry(0.5, 24, 16);
  const ico = new THREE.IcosahedronGeometry(0.5, 3);
  const messy = new THREE.BufferGeometry();
  messy.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0.5, 0, 0, 3, 3, 3], 3));
  messy.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 1, 1, 0.5, 0, 0, 0], 2));
  messy.setIndex([0, 1, 2, 1, 3, 2, 0, 4, 1]); // the last: collinear
  const worst: string[] = [];
  for (const [name, geometry] of [['flat', flat], ['ripple', ripple], ['cylinder', cylinder], ['sphere', sphere], ['icosahedron', ico], ['messy', messy]] as const) {
    const cloth = world.addCloth(geometry, { thickness: 0.005 })!;
    const material = new THREE.MeshStandardNodeMaterial();
    const mesh = new ClothMesh(world, cloth, { material });
    const t = cloth.topology;
    const attr = (n: string) => mesh.geometry.getAttribute(n);
    // One draw vertex per source vertex, with the source's own attributes; and its triangles, less the degenerate ones
    assert.equal(attr('position').count, geometry.getAttribute('position').count, `${name}: render vertex count`);
    for (const n of ['position', 'uv']) if (geometry.getAttribute(n)) assert.equal(attr(n), geometry.getAttribute(n), `${name}: ${n} is the source's`);
    assert.equal(attr(CLOTH_ATTRIBUTES.slot).count, t.vertexCount);
    assert.equal(attr(CLOTH_ATTRIBUTES.ring0).itemSize, 4);
    assert.equal(attr(CLOTH_ATTRIBUTES.ring1).count, t.vertexCount);
    assert.equal(mesh.geometry.getAttribute('normal'), undefined, 'normals are the shader\'s');
    const drawn = (mesh.geometry.index ? mesh.geometry.index.count : attr('position').count) / 3;
    assert.equal(drawn, t.renderTriangleCount - t.droppedTriangles.length, `${name}: triangles drawn`);
    // Each render vertex follows its welded particle's slot
    const positions = cloth.set.positions;
    for (let v = 0; v < t.vertexCount; v++) {
      const p = t.renderToParticle[v];
      if (p < 0) continue;
      assert.equal(attr(CLOTH_ATTRIBUTES.slot).array[v], cloth.set.slot(p), `${name}: vertex ${v}'s slot`);
    }
    // The normals the shader formula gives: unit, equal to the CPU's one-ring normal, equal across seams
    const cpu = ringNormals(t, oneRings(t), positions);
    let cosine = 1;
    let worstUnit = 0;
    for (let v = 0; v < t.vertexCount; v++) {
      if (t.renderToParticle[v] < 0) continue;
      const n = shaderNormal(mesh, positions, v);
      worstUnit = Math.max(worstUnit, Math.abs(Math.hypot(...n) - 1));
      const p = t.renderToParticle[v];
      cosine = Math.min(cosine, n[0] * cpu[3 * p] + n[1] * cpu[3 * p + 1] + n[2] * cpu[3 * p + 2]);
    }
    assert.ok(worstUnit < 1e-12 && cosine > 1 - 1e-12, `${name}: unit ${worstUnit}, against the CPU formula ${cosine}`);
    // Flat and curved against the geometry: flat is +z exactly; curved within a few degrees of the surface's own
    const normals = geometry.getAttribute('normal');
    if (name === 'flat') {
      for (let v = 0; v < t.vertexCount; v++) assert.ok(Math.abs(shaderNormal(mesh, positions, v)[2] - 1) < 1e-6, 'flat: +z');
    } else if (normals) {
      let least = 1;
      for (let v = 0; v < t.vertexCount; v++) {
        if (t.renderToParticle[v] < 0) continue;
        const n = shaderNormal(mesh, positions, v);
        least = Math.min(least, n[0] * normals.getX(v) + n[1] * normals.getY(v) + n[2] * normals.getZ(v));
      }
      worst.push(`${name} ${(Math.acos(Math.min(1, least)) * 180 / Math.PI).toFixed(2)}°`);
      assert.ok(least > 0.95, `${name}: within 18° of the geometry's own normals (${least})`);
    }
    // Two-sided, with its own nodes set; a mesh at the identity
    assert.equal(mesh.material.side, THREE.DoubleSide);
    assert.ok(mesh.material.positionNode && mesh.material.normalNode, 'position and normal nodes');
    assert.equal(mesh.frustumCulled, false);
    // Only a sphere's poles (24 triangles on one vertex) overflow the ring of 8: 17 triangles each are subsampled
    assert.equal(mesh.droppedRingTriangles, name === 'sphere' ? 34 : 0, `${name}: triangles beyond the ring`);
    mesh.geometry.dispose();
    assert.throws(() => mesh.onBeforeRender(), /geometry was disposed/);
    cloth.remove();
    material.dispose();
  }
  console.log(`ClothMesh normals from the shader formula against the geometries' own: ${worst.join(', ')} (not rendered: no browser)`);
  // The seam: both render vertices of a welded particle carry one slot and one ring
  const seamCloth = world.addCloth(cylinder, { thickness: 0.005 })!;
  const seamMesh = new ClothMesh(world, seamCloth);
  const a = seamMesh.geometry;
  for (let row = 0; row <= 6; row++) {
    const [first, copy] = [row * 21, row * 21 + 20];
    for (const name of [CLOTH_ATTRIBUTES.slot, CLOTH_ATTRIBUTES.ring0, CLOTH_ATTRIBUTES.ring1]) {
      const item = a.getAttribute(name).itemSize;
      assert.deepEqual([...(a.getAttribute(name).array as Float32Array).subarray(first * item, first * item + item)], [...(a.getAttribute(name).array as Float32Array).subarray(copy * item, copy * item + item)], `seam row ${row} ${name}`);
    }
  }
  // A shared material is copied for the second mesh; the cloth removed draws nothing; a destroyed world refuses
  const shared = new THREE.MeshStandardNodeMaterial();
  const one = new ClothMesh(world, seamCloth, { material: shared });
  const two = new ClothMesh(world, seamCloth, { material: shared });
  assert.equal(one.material, shared);
  assert.notEqual(two.material, shared);
  seamCloth.remove();
  seamMesh.onBeforeRender();
  assert.deepEqual([seamMesh.geometry.drawRange.start, seamMesh.geometry.drawRange.count], [0, 0]);
  assert.throws(() => new ClothMesh(world, seamCloth), /live cloth of this world/);
  const other = await World.create({ device, maxBodies: 2, maxParticles: 100 });
  assert.throws(() => new ClothMesh(world, other.addCloth(new THREE.PlaneGeometry(1, 1, 2, 2))!), /live cloth of this world/);
  other.destroy();
  const noRegion = await World.create({ renderer, maxBodies: 2 });
  assert.throws(() => new ClothMesh(noRegion, seamCloth), /no particle region/);
  noRegion.destroy();
  world.destroy();
  assert.throws(() => seamMesh.onBeforeRender(), /destroyed/i);
  assert.equal(info.memory.storageAttributes, 0, 'nothing left in the renderer\'s storage');
  const noRenderer = await World.create({ device, maxBodies: 2, maxParticles: 100 });
  assert.throws(() => new ClothMesh(noRenderer, noRenderer.addCloth(new THREE.PlaneGeometry(1, 1, 2, 2))!), /no body attribute/);
  noRenderer.destroy();
});

gpuTest('ClothMesh: detail uses live coarse slots and preserves source geometry', async device => {
  const world = await World.create({ renderer: rendererFor(device).renderer, maxBodies: 4, maxParticles: 625 });
  const coarse = new THREE.PlaneGeometry(.96, .96, 24, 24);
  const detail = new THREE.PlaneGeometry(.96, .96, 96, 96);
  try {
    const cloth = world.addCloth(coarse)!;
    const mesh = new ClothMesh(world, cloth, { surface: { geometry: detail, maxDistance: 1e-5 } });
    const slots = mesh.geometry.getAttribute('surfaceSlots'), weights = mesh.geometry.getAttribute('surfaceWeights');
    assert.equal(slots.count, 9409);
    assert.equal(cloth.set.count, 625);
    assert.equal(detail.getAttribute('surfaceSlots'), undefined);
    assert.ok(mesh.material.positionNode && mesh.material.normalNode);
    for (let i = 0; i < slots.count; i++) {
      for (let axis = 0; axis < 3; axis++) {
        let value = 0;
        for (let k = 0; k < 3; k++) {
          const p = slots.getComponent(i, k) - cloth.set.slot(0);
          value += weights.getComponent(i, k) * cloth.topology.positions[3 * p + axis];
        }
        assert.ok(Math.abs(value - detail.attributes.position.getComponent(i, axis)) < 1e-6);
      }
    }
    mesh.geometry.dispose();
    mesh.material.dispose();
  } finally {
    coarse.dispose();
    detail.dispose();
    world.destroy();
  }
});
