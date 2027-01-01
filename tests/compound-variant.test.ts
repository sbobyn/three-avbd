// Compound bodies through World.addCompound (STE-3343 WC-10 slice 2, docs/WORLD_COLLIDERS_DESIGN.md §3) on a recording
// fake device (the pattern of tests/mesh-variant.test.ts; no GPU, no shader compilation):
//   - the default modules are byte-identical with the compound code present: every geometryContacts, emitStaged and
//     raycast variant without compounds is the text it was (the SHA-256 pins of tests/mesh-variant.test.ts and
//     tests/capsule-variant.test.ts hold the rest, unchanged);
//   - a World without a compound compiles no compound code; the first compound compiles the geometry path with the
//     compound variants of geometryContacts and emitStaged (once, no layout beyond the geometry path's two, none wider
//     than 8 storage buffers), and the next raycast the compound raycast variant; a second compound compiles nothing;
//   - its body: shape 'compound', placed at the centre of mass on the principal axes, one geometry record a shape,
//     released with the last body using it;
//   - the record packed by the GPU side (geometry-buffer.ts packCompoundShape) is the one src/lib/compound.ts packs;
//   - with a static mesh or heightfield (slice 3), either added first, geometryContacts is recompiled as the variant
//     with the parts' triangle code, at the same layout; particles are accepted;
//   - hull parts (2026-12-04): the first compiles geometryContacts' hull part variant once, on 8 storage buffers too (no
//     wider layout; without compounds the flag changes nothing), a mesh after it recompiles with the parts' hull
//     triangle code, a part's hull record is one a HullShape, shared by the parts using it and released with the last,
//     and the GPU packs the record src/lib/compound.ts packs with the hull's offset;
//   - capsules and hulls, as bodies or parts (STE-4440, refused until 2026-12-30): the first pair that can meet compiles
//     the variant that collides them, once, and a World without the pair the text it did;
//   - the refusals that remain (fixed storage, sensors) and capabilities.compounds.
// GPU behaviour is in tests-gpu/compounds.gpu.test.ts and tests-gpu/compound-mesh.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { composeCompound, packCompoundRecord, placeCompound, type CompoundPart } from '../src/lib/compound.ts';
import { makeRaycastWGSL } from '../src/avbd3d/gpu/raycast.ts';
import { packCompoundShape } from '../src/avbd3d/gpu/geometry-buffer.ts';
import { convexHull } from '../src/avbd3d/hull.ts';
import { emitStagedWGSL, makeEmitStagedWGSL, makeGeometryContactsWGSL } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { compoundHullVertexContactsWGSL } from '../src/avbd3d/gpu/wgsl-hull-vertices.ts';
import { solidHeightfieldsWGSL } from '../src/avbd3d/gpu/wgsl-solid-heightfields.ts';
import { ccdGeometryWGSL } from '../src/avbd3d/gpu/wgsl-ccd.ts';
import { convexCompoundWGSL } from '../src/avbd3d/gpu/wgsl-ccd-convex.ts';
import { makeBroadphaseWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { geometryArgsWGSL } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { DUMBBELL_PARTS, L_PARTS, shapeOf } from './helpers/compounds.ts';
import { gridMesh } from './helpers/meshes.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };
const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

/** Logs every buffer, layout, module, pipeline and dispatch. */
function fakeDevice(storage = 8) {
  const log: string[] = [];
  const modules: string[] = [];
  const pass = { setPipeline: (p: Any) => log.push(`pipe ${p.entryPoint}`), setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, writeTimestamp() {}, end() {} };
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: storage, ...LIMITS },
    features: new Set<string>(),
    lost: new Promise(() => undefined),
    queue: { writeBuffer: (b: Any) => log.push(`w ${b.label}`), submit() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createBuffer: (d: GPUBufferDescriptor) => (log.push(`buf ${d.label}`), { label: d.label ?? '', size: d.size, usage: d.usage, destroy() {}, getMappedRange: () => new ArrayBuffer(d.size), unmap() {}, mapAsync: () => new Promise(() => undefined) }),
    createBindGroupLayout: (d: Any) => (log.push(`layout ${d.label} ${JSON.stringify(d.entries)}`), { label: d.label ?? '', entries: [...d.entries] }),
    createPipelineLayout: (d: Any) => ({ bindGroupLayouts: [...d.bindGroupLayouts] }),
    createShaderModule: (d: Any) => (modules.push(d.code), { code: d.code }),
    createComputePipeline: (d: Any) => (log.push(`pipeline ${d.compute.entryPoint}`), { label: d.label, entryPoint: d.compute.entryPoint, module: d.compute.module, getBindGroupLayout: () => ({}) }),
    createBindGroup: () => ({}),
    createQuerySet: () => ({ destroy() {} }),
    createCommandEncoder: () => ({ clearBuffer() {}, copyBufferToBuffer() {}, resolveQuerySet() {}, finish: () => ({}), beginComputePass: () => pass }),
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  return { device: device as GPUDevice, log, modules };
}

/** Storage buffers (not uniforms) of each layout logged. */
const layouts = (log: string[]) => log.filter((l) => l.startsWith('layout ')).map((l) => ({ label: l.slice(7, l.indexOf(' [')), storage: (JSON.parse(l.slice(l.indexOf('['))) as Any[]).filter((e) => e.buffer.type !== 'uniform').length }));
const compoundCode = (modules: string[]) => modules.filter((code) => code.includes('compoundContacts') || code.includes('previousChildManifold') || code.includes('compoundRayHit'));
const traceModules = (modules: string[]) => modules.filter((code) => code.includes('fn trace('));

test('without compounds every geometry, emit and raycast module is the text it was', () => {
  assert.equal(makeEmitStagedWGSL(false), emitStagedWGSL);
  assert.notEqual(makeEmitStagedWGSL(true), emitStagedWGSL);
  for (let k = 0; k < 16; k++) {
    const [capsules, heightfields, boxes, hulls] = [k & 1, k & 2, k & 4, k & 8].map(Boolean);
    const plain = makeGeometryContactsWGSL(capsules, heightfields, boxes, hulls);
    assert.equal(makeGeometryContactsWGSL(capsules, heightfields, boxes, hulls, false), plain);
    assert.equal(makeGeometryContactsWGSL(capsules, heightfields, boxes, hulls, false, true), plain, 'meshes alone: no compound code');
    assert.ok(!plain.includes('compound') && !plain.includes('COMPOUND'), `variant ${k}: no compound code`);
    const variant = makeGeometryContactsWGSL(capsules, heightfields, boxes, hulls, true);
    assert.ok(variant.includes('fn compoundContacts('), `variant ${k}: compound code`);
    // The compound variant is the plain module with the compound block and branch added, nothing else changed
    assert.ok(variant.length > plain.length);
    assert.ok(!variant.includes('compoundGeometryContacts'), `variant ${k}: no mesh code without meshes`);
    const meshes = makeGeometryContactsWGSL(capsules, heightfields, boxes, hulls, true, true);
    assert.ok(meshes.includes('fn compoundGeometryContacts(') && meshes.includes('fn childPolyContacts(') && meshes.includes('fn childCapsuleContacts('), `variant ${k}: the parts' triangle code`);
  }
  for (let k = 0; k < 8; k++) {
    const [capsules, geometry, heightfields] = [k & 1, k & 2, k & 4].map(Boolean);
    const plain = makeRaycastWGSL(capsules, geometry, heightfields);
    assert.equal(makeRaycastWGSL(capsules, geometry, heightfields, false), plain);
    assert.ok(!plain.includes('compound'));
  }
});

test('the first compound compiles the geometry path with its compound variants, once, and no wider layout', async () => {
  for (const [storage, capsule] of [[8, false], [8, true], [9, false]] as const) {
    const f = fakeDevice(storage);
    const world = await World.create({ device: f.device, maxBodies: 32 });
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    world.addSphere({ radius: 0.2, position: [0, 1, 0] });
    if (capsule) world.addCapsule({ radius: 0.1, halfLength: 0.3, position: [1, 1, 0] });
    world.step();
    void world.raycast([0, 5, 0], [0, -1, 0]);
    assert.equal(world.capabilities.compounds, true);
    assert.deepEqual(compoundCode(f.modules), [], 'no compound code before a compound');
    const before = f.modules.length;
    const layoutsBefore = layouts(f.log).length;
    const L = world.addCompound({ parts: L_PARTS, position: [0, 1, 2], density: 300 })!;
    assert.equal(L.shape, 'compound');
    assert.deepEqual(f.modules.slice(before), [makeBroadphaseWGSL(false, false, true), geometryArgsWGSL, makeGeometryContactsWGSL(capsule, false, false, false, true), makeEmitStagedWGSL(true)],
      `${storage}${capsule ? ', capsules' : ''}: the geometry path, compiled as its compound variants`);
    assert.deepEqual(layouts(f.log).slice(layoutsBefore), [{ label: 'geometry contacts 3d', storage: 5 }, { label: 'geometry args 3d', storage: 2 }]);
    assert.ok(layouts(f.log).every((l) => l.storage <= storage), `at most ${storage} storage buffers a layout`);
    world.step();
    const step = f.log.slice(f.log.lastIndexOf('pipe beginFrame')).filter((l) => l.startsWith('pipe '));
    assert.ok(step.indexOf('pipe geometryContacts') >= 0 && step.indexOf('pipe emitStaged') > step.indexOf('pipe geometryContacts'));
    void world.raycast([0, 5, 0], [0, -1, 0]);
    assert.equal(traceModules(f.modules).at(-1), makeRaycastWGSL(capsule, true, false, true));
    // A second compound, of another shape, compiles nothing (beyond what any new body compiles) and no raycaster
    const settled = f.modules.length;
    world.addCompound({ parts: DUMBBELL_PARTS, position: [2, 1, 2] });
    world.step();
    void world.raycast([0, 5, 0], [0, -1, 0]);
    assert.deepEqual(compoundCode(f.modules.slice(settled)), []);
    assert.ok(!f.modules.slice(settled).some((code) => code.includes('fn trace(') || code.includes('fn geometryContacts(')));
    world.destroy();
  }
});

test('a compound with a static mesh or heightfield, either added first, recompiles geometryContacts with the parts\' triangle code, no wider', async () => {
  const adds: [string, (w: World) => unknown, boolean][] = [
    ['mesh', (w) => w.addStaticMesh(gridMesh(2, 2, 1)), false],
    ['heightfield', (w) => w.addHeightfield({ heights: new Array(9).fill(0), rows: 3, columns: 3, size: [2, 2] }), true],
  ];
  // 2026-12-04 (STE-3730): with a heightfield the module is solidHeightfieldsWGSL's by default (layout.ts
  // SOLID_HEIGHTFIELDS); `solidHeightfields: false` compiles the module of before, as this test pinned it then
  for (const [name, add, heightfields] of adds) for (const solid of [false, true]) {
    for (const compoundFirst of [true, false]) {
      const f = fakeDevice(8);
      const world = await World.create({ device: f.device, maxBodies: 16, ...(solid ? {} : { solidHeightfields: false }) });
      if (compoundFirst) world.addCompound({ parts: L_PARTS, position: [0, 1, 0] });
      else add(world);
      world.step();
      if (compoundFirst) add(world);
      else world.addCompound({ parts: L_PARTS, position: [0, 1, 0] });
      world.step();
      const geometry = f.modules.filter((code) => code.includes('fn geometryContacts('));
      assert.equal(geometry.at(-1), solidHeightfieldsWGSL(makeGeometryContactsWGSL(false, heightfields, false, false, true, true), heightfields && solid), `${name}, ${compoundFirst ? 'the compound first' : 'the compound second'}${solid ? '' : ', solidHeightfields false'}`);
      assert.ok(layouts(f.log).every((l) => l.storage <= 8), 'at most 8 storage buffers a layout');
      assert.equal(world.capabilities.compounds, true);
      world.destroy();
    }
  }
});

test('hull parts: the first compiles the hull part variant once, on 8 storage buffers, no wider; a mesh after it adds their triangle code', async () => {
  for (let k = 0; k < 64; k++) {
    const [capsules, heightfields, boxes, hulls, compounds, meshes] = [1, 2, 4, 8, 16, 32].map((b) => (k & b) !== 0);
    const without = makeGeometryContactsWGSL(capsules, heightfields, boxes, hulls, compounds, meshes);
    const withHulls = makeGeometryContactsWGSL(capsules, heightfields, boxes, hulls, compounds, meshes, true);
    if (!compounds) assert.equal(withHulls, without, `variant ${k}: no compounds, nothing changed`);
    else {
      assert.ok(withHulls.includes('fn collideHullPieces(') && !without.includes('collideHullPieces'), `variant ${k}: the hull part code`);
      assert.equal(withHulls.includes('fn geoPieceOf('), meshes, `variant ${k}: the parts' hull triangle code with meshes`);
      // Hull vertex contacts (2026-12-04): the part narrowphase's kept points and repackHullFeature's clip, once each
      const vertices = compoundHullVertexContactsWGSL(withHulls, true);
      assert.equal(vertices.split('index[keep] = 128u + v;').length - 1, 1, `variant ${k}: the vertex contacts`);
      assert.equal(vertices.split('Hull vertex contacts (compound-keys.ts HULL_VERTEX_INDEX)').length - 1, 1, `variant ${k}: their keys`);
      assert.throws(() => compoundHullVertexContactsWGSL(without, true), /no longer holds hullFaceContact's kept points \(0 found/);
    }
  }
  // 2026-12-04 (STE-3343): hull parts take hull vertex contacts with the option (on by default, STE-3702), the
  // geometry module compoundHullVertexContactsWGSL's; `hullVertexContacts: false` compiles the module of before, as
  // this test pinned it then
  for (const vertices of [false, true]) {
    const geometry = (...args: Parameters<typeof makeGeometryContactsWGSL>) => compoundHullVertexContactsWGSL(makeGeometryContactsWGSL(...args), vertices);
    const f = fakeDevice(8);
    const world = await World.create({ device: f.device, maxBodies: 16, ...(vertices ? {} : { hullVertexContacts: false }) });
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    world.step();
    const before = f.modules.length;
    const rock = world.addCompound({ parts: [hullPart(), { shape: 'box', size: [0.2, 0.2, 0.6], position: [0, 0, 0.4] }], position: [0, 1, 0] })!;
    assert.equal(rock.shape, 'compound');
    assert.deepEqual(f.modules.slice(before), [makeBroadphaseWGSL(false, false, true), geometryArgsWGSL, geometry(false, false, false, false, true, false, true), makeEmitStagedWGSL(true)], 'the hull part variant, compiled once');
    assert.ok(layouts(f.log).every((l) => l.storage <= 8), 'at most 8 storage buffers a layout');
    assert.equal(f.modules.some((code) => code.includes('Hull vertex contacts (compound-keys.ts HULL_VERTEX_INDEX)')), vertices);
    assert.equal(world.solver.hasCompoundHulls, true);
    world.step();
    // A second one and one without hull parts compile nothing
    const settled = f.modules.length;
    world.addCompound({ parts: [hullPart()], position: [2, 1, 0] });
    world.addCompound({ parts: L_PARTS, position: [-2, 1, 0] });
    world.step();
    assert.deepEqual(compoundCode(f.modules.slice(settled)), []);
    // A mesh: geometryContacts again, with the parts' hull triangle code
    world.addStaticMesh(gridMesh(2, 2, 1));
    world.step();
    assert.equal(f.modules.filter((code) => code.includes('fn geometryContacts(')).at(-1), geometry(false, false, false, false, true, true, true));
    world.destroy();
  }
  // With CCD on too (STE-3343 WC-13 slice 2, 2026-12-04): both rewrites, CCD's first then the hull vertex contacts (the
  // contacts modules' order; the two commute on every hull part variant)
  {
    const f = fakeDevice(8);
    const world = await World.create({ device: f.device, maxBodies: 16, ccd: { minSpeed: 2 } });
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    world.addCompound({ parts: [hullPart(), { shape: 'box', size: [0.2, 0.2, 0.6], position: [0, 0, 0.4] }], position: [0, 1, 0] });
    world.step();
    const code = f.modules.filter((m) => m.includes('fn geometryContacts(')).at(-1)!;
    const plain = makeGeometryContactsWGSL(false, false, false, false, true, false, true);
    assert.equal(code, compoundHullVertexContactsWGSL(convexCompoundWGSL(ccdGeometryWGSL(plain), false), true));
    assert.equal(code, convexCompoundWGSL(ccdGeometryWGSL(compoundHullVertexContactsWGSL(plain, true)), false));
    assert.ok(code.includes('fn clipPolyTime('));
    assert.ok(code.includes('Hull vertex contacts (compound-keys.ts HULL_VERTEX_INDEX)') && code.includes('index[keep] = 128u + v;') && code.includes('CCD (WC-13)'));
    world.destroy();
  }
  // A world whose compounds have no hull part keeps the variant it had
  const g = fakeDevice(8);
  const plain = await World.create({ device: g.device, maxBodies: 16 });
  plain.addCompound({ parts: L_PARTS });
  plain.step();
  assert.ok(!g.modules.some((code) => code.includes('collideHullPieces')));
  assert.equal(plain.solver.hasCompoundHulls, false);
  plain.destroy();
});

test('a hull part\'s record is one a HullShape, shared by the parts using it and released with the last', async () => {
  const f = fakeDevice(9);
  const world = await World.create({ device: f.device, maxBodies: 16 });
  const hull = convexHull([0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4, 0.3, 0.3, 0.3])!;
  const parts: CompoundPart[] = [{ shape: 'hull', hull }, { shape: 'hull', hull, position: [0.6, 0, 0] }];
  const a = world.addCompound({ parts, position: [0, 1, 0] })!;
  const b = world.addCompound({ parts, position: [0, 3, 0] })!;
  world.step();
  const hulls = (world.solver as Any).hullSlots as Map<unknown, { refs: number; offset: number }>;
  assert.equal(hulls.size, 1, 'one hull record');
  assert.equal(hulls.get(hull)!.refs, 4, 'one reference a part (each compound its own shape)');
  assert.ok(!f.modules.some((code) => code.includes('fn collidePoly(') && code.includes('fn narrowphase(')), 'no native hull narrowphase compiled');
  a.remove();
  world.step();
  assert.equal(hulls.get(hull)!.refs, 2);
  b.remove();
  world.step();
  assert.equal(hulls.size, 0, 'released with the last');
  world.destroy();
});

test('a compound body sits at its centre of mass on its principal axes; bodies of one shape share a record', async () => {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 32 });
  const rotation: [number, number, number, number] = [0, Math.sin(0.3), 0, Math.cos(0.3)];
  const L = world.addCompound({ parts: L_PARTS, position: [1, 2, 3], rotation, density: 300, friction: 0.7 })!;
  const composed = composeCompound(L_PARTS, { density: 300, friction: 0.7 });
  const place = placeCompound(composed, [1, 2, 3], rotation);
  L.position.forEach((v, k) => assert.ok(Math.abs(v - place.position[k]) < 1e-12));
  L.rotation.forEach((v, k) => assert.ok(Math.abs(v - place.rotation[k]) < 1e-12));
  assert.deepEqual([...L.size], [...shapeOf(composed).size]);
  assert.equal(L.compound!.mass, composed.mass);
  world.step();
  const slots = (world.solver as Any).compoundSlots as Map<unknown, { refs: number }>;
  assert.equal(slots.size, 1);
  // One record a shape (a body's own): another L is a second shape, released with its body
  const other = world.addCompound({ parts: L_PARTS, position: [3, 2, 3] })!;
  world.step();
  assert.equal(slots.size, 2);
  other.remove();
  world.step();
  assert.equal(slots.size, 1);
  L.remove();
  world.step();
  assert.equal(slots.size, 0);
  world.destroy();
});

test('the GPU packs the compound record src/lib/compound.ts packs', () => {
  const parts: CompoundPart[][] = [L_PARTS, DUMBBELL_PARTS, [
    { shape: 'box', size: [2, 0.4, 1], position: [0, 0.5, 0], friction: 0.2 },
    { shape: 'sphere', radius: 0.3, position: [0.8, 1, 0], density: 3 },
    { shape: 'capsule', radius: 0.1, halfLength: 0.5, position: [-0.8, 1, 0], rotation: [0.1, 0.2, 0.3, 0.927] },
  ]];
  for (const p of parts) {
    const composed = composeCompound(p, { friction: 0.6 });
    assert.deepEqual(packCompoundShape(shapeOf(composed).children), packCompoundRecord(composed));
  }
  // Hull parts: SHAPE_HULL + their record's offset, as the allocator gives it
  const composed = composeCompound([hullPart(), { shape: 'box', size: [0.3, 0.3, 0.3], position: [0.5, 0, 0] }, hullPart()], {});
  const offsets = [17, -1, 4242];
  assert.deepEqual(packCompoundShape(shapeOf(composed).children, (i) => offsets[i]), packCompoundRecord(composed, (c) => offsets[c.index]));
  assert.throws(() => packCompoundShape(shapeOf(composed).children), /child 0 is a hull; pass hullOffset/);
});

const hullPart = (): CompoundPart => ({ shape: 'hull', points: [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4] });

test('many parts added to a running world select one pipeline, with a serial fallback for CCD and smaller groups', async () => {
  for (const [width, ccd] of [[256, false], [128, false], [256, true]] as const) {
    const f = fakeDevice(8);
    Object.assign(f.device.limits, { maxComputeWorkgroupSizeX: width, maxComputeInvocationsPerWorkgroup: width });
    const w = await World.create({ device: f.device, maxBodies: 16, ...(ccd ? { ccd: { minSpeed: 2 } } : {}) });
    try {
      w.addCompound({ parts: L_PARTS });
      w.step();
      const start = f.modules.length;
      const parts: CompoundPart[] = [hullPart(), { shape: 'capsule', radius: 0.1, halfLength: 0.3 },
        ...Array.from({ length: 4 }, (_, i): CompoundPart => ({ shape: 'sphere', radius: 0.1, position: [i + 1, 0, 0] }))];
      for (let i = 0; i < 2; i++) { w.addCompound({ parts }); w.step(); }
      const modules = f.modules.slice(start).filter(m => m.includes('fn geometryContacts('));
      assert.equal(modules.length, 1);
      assert.ok(modules[0].includes('fn capsuleHull('));
      assert.equal(modules[0].includes('fn childMask('), width >= 256 && !ccd);
      assert.equal(modules[0].includes('CCD (WC-13)'), ccd);
    } finally {
      w.destroy();
    }
  }
});

test('capsules and hulls, as bodies or parts (STE-4440): the variant that collides them compiles once, when the two can first meet', async () => {
  const points = [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4];
  const capsulePart: CompoundPart = { shape: 'capsule', radius: 0.1, halfLength: 0.3 };
  const adds: Record<string, (w: World) => unknown> = {
    'a capsule': (w) => w.addCapsule({ radius: 0.1, halfLength: 0.3 }),
    'a hull': (w) => w.addHull({ points }),
    'a hull part': (w) => w.addCompound({ parts: [hullPart()] }),
    'a capsule part': (w) => w.addCompound({ parts: [capsulePart] }),
    'both parts': (w) => w.addCompound({ parts: [capsulePart, hullPart()] }),
  };
  const meets = (code: string) => code.includes('fn capsuleHull(');
  const geometryModules = (f: ReturnType<typeof fakeDevice>) => f.modules.filter((code) => code.includes('fn geometryContacts('));
  for (const [names, bodyCapsules] of [
    [['a capsule', 'a hull part'], true], [['a hull part', 'a capsule'], true],
    [['a hull', 'a capsule part'], false], [['a capsule part', 'a hull'], false],
    [['a hull part', 'a capsule part'], false], [['a capsule part', 'a hull part'], false],
    [['both parts'], false],
  ] as [string[], boolean][]) {
    const f = fakeDevice(9), world = await World.create({ device: f.device, maxBodies: 16 }), name = names.join(', then ');
    names.forEach((n, i) => {
      if (i === names.length - 1) assert.equal(geometryModules(f).some(meets), false, `${name}: no such code before the pair`);
      assert.ok(adds[n](world), name);
      world.step();
    });
    assert.equal(geometryModules(f).at(-1), compoundHullVertexContactsWGSL(makeGeometryContactsWGSL(bodyCapsules, false, false, false, true, false, true, true), true), name);
    const settled = f.modules.length;
    for (const add of [adds['both parts'], adds['a hull part'], adds['a capsule part']]) assert.ok(add(world));
    world.step();
    assert.equal(f.modules.length, settled, `${name}: more of them compile nothing`);
    assert.ok(layouts(f.log).every((l) => l.storage <= 9), name);
    world.destroy();
  }
  // Without the pair, every variant is the text it was
  for (let k = 0; k < 64; k++) {
    const flags = [1, 2, 4, 8, 16, 32].map((b) => (k & b) !== 0) as [boolean, boolean, boolean, boolean, boolean, boolean];
    for (const hulls of [false, true]) assert.equal(makeGeometryContactsWGSL(...flags, hulls, false), makeGeometryContactsWGSL(...flags, hulls));
    assert.equal(makeGeometryContactsWGSL(...flags, false, true), makeGeometryContactsWGSL(...flags, false), 'capsules without hulls');
  }
});

test('refusals that remain, each changing nothing; meshes, heightfields and particles accepted; capabilities.compounds', async () => {
  const make = async (options: Partial<WorldOptions> = {}, storage = 8) => {
    const f = fakeDevice(storage);
    return { f, world: await World.create({ device: f.device, maxBodies: 16, ...options }) };
  };
  const unchanged = async (world: World, f: ReturnType<typeof fakeDevice>, add: () => unknown, pattern: RegExp) => {
    const modules = f.modules.length;
    const slot = world.addBox({ size: [1, 1, 1] })!;
    assert.throws(add, pattern);
    assert.equal(f.modules.length, modules, 'nothing compiled');
    const next = world.addBox({ size: [1, 1, 1] })!;
    assert.equal(next.id, slot.id + 1, 'no ID taken');
  };
  {
    const { world } = await make();
    world.addStaticMesh(gridMesh(2, 2, 1));
    world.addHeightfield({ heights: new Array(9).fill(0), rows: 3, columns: 3, size: [2, 2] });
    assert.ok(world.addCompound({ parts: L_PARTS }), 'with a mesh and a heightfield');
  }
  {
    // A compound first: meshes and heightfields are accepted after it, and native hulls (2026-12-04, STE-3343: until
    // then refused, "native hulls are not collided with them yet"), which compile the compound variant that collides
    // hulls as hulls; box-fallback hulls are boxes
    const { f, world } = await make({}, 9);
    const L = world.addCompound({ parts: L_PARTS })!;
    assert.ok(world.addStaticMesh(gridMesh(2, 2, 1)));
    assert.ok(world.addHeightfield({ heights: new Array(9).fill(0), rows: 3, columns: 3, size: [2, 2] }));
    assert.equal(world.solver.hasCompoundHulls, false);
    assert.ok(world.addHull({ points: [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4] }), 'a native hull beside a compound');
    assert.equal(world.solver.hasCompoundHulls, true);
    world.step();
    const geometry = f.modules.filter((code) => code.includes('fn geometryContacts(')).at(-1)!;
    assert.ok(geometry.includes('fn collideHullPieces(') && geometry.includes('A native hull body (2026-12-04)') && geometry.includes('index[keep] = 128u + v;'), 'the hull variant, with native hulls as hull pieces');
    assert.throws(() => L.setSensor(true), /a compound cannot be a sensor/);
  }
  {
    const { world } = await make({}, 8);
    world.addCompound({ parts: L_PARTS });
    assert.ok(world.addHull({ points: [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4] }), 'a box-fallback hull collides as its box');
  }
  {
    // A native hull first: a compound after it (2026-12-04; until then refused, "compounds and native hulls are not
    // collided yet") compiles the compound variant that collides hulls as hulls, once
    const { f, world } = await make({}, 9);
    world.addHull({ points: [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4] });
    world.step();
    const before = f.modules.length;
    assert.ok(world.addCompound({ parts: L_PARTS }), 'a compound beside a native hull');
    assert.equal(world.solver.hasCompoundHulls, true);
    world.step();
    const geometry = f.modules.slice(before).filter((code) => code.includes('fn geometryContacts('));
    assert.deepEqual(geometry, [compoundHullVertexContactsWGSL(makeGeometryContactsWGSL(false, false, false, false, true, false, true), true)], 'the hull variant, compiled once');
  }
  {
    const { world } = await make({ maxParticles: 16 });
    assert.equal(world.capabilities.compounds, true);
    assert.ok(world.addCompound({ parts: L_PARTS }), 'in a World with particles');
  }
  {
    const { world } = await make({ storage: { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } });
    assert.equal(world.capabilities.compounds, false);
    assert.throws(() => world.addCompound({ parts: L_PARTS }), /compounds need adaptive storage/);
  }
  {
    const { f, world } = await make();
    world.addBox({ size: [1, 1, 1], sensor: true });
    await unchanged(world, f, () => world.addCompound({ parts: L_PARTS }), /not supported in a World with sensors/);
  }
});
