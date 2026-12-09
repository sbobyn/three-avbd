// Vertex–triangle self-contact, host side (STE-3691 S1, docs/SELF_CONTACT_DESIGN.md §3 and §4.5), on a recording fake
// device (no GPU, no shader compilation):
//   - the defaults: a cloth World without `selfContact` makes, writes, compiles and dispatches what origin/main did
//     (tests/self-collision.test.ts's scenario and pins, copied unchanged), and no default module holds any of it;
//   - with it: the mesh passes and rows, each rewrite once, every pipeline within 8 storage buffers (9 with hulls,
//     as the contacts layout already is), the pairs and adjacency sized for it, reuse forced off;
//   - the reader audit (§3.4): every module that reads a manifold's contact points takes the mesh branch first, or
//     cannot see a mesh manifold;
//   - the refusals;
//   - the pad (opt-in, docs/SELF_CONTACT_DESIGN.md §15): 'relative' compiles the default's text; 'directional'
//     rewrites each test and filter once; 'speed' (measured, removed) is refused.
// GPU behaviour is in tests-gpu/mesh-contact.gpu.test.ts.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import * as THREE from 'three/webgpu';
import { MESH_CANDIDATES_WGSL, meshCandidatesWGSL, meshContactsWGSL, meshParticlesWGSL, meshSolveWGSL, meshTopologyWGSL } from '../src/avbd3d/gpu/wgsl-mesh-contact.ts';
import { World } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-device.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

/** tests/self-collision.test.ts's logging device, plus each pipeline's storage buffers (over its layouts). */
function loggingDevice(storage = 8) {
  const device: Any = fakeDevice(storage);
  const log: string[] = [];
  const pipelines: { label: string; storage: number }[] = [];
  const bytes = (data: Any, dOff = 0, size?: number) => {
    const unit = ArrayBuffer.isView(data) ? (data as Any).BYTES_PER_ELEMENT ?? 1 : 1;
    const u = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
    return u.slice(dOff * unit, size === undefined ? undefined : (dOff + size) * unit);
  };
  const wrap = (o: Any, name: string, f: (...a: Any[]) => void) => {
    const inner = o[name].bind(o);
    o[name] = (...a: Any[]) => (f(...a), inner(...a));
  };
  wrap(device, 'createBuffer', (d: Any) => log.push(`buf ${d.label} ${d.size} ${d.usage}`));
  wrap(device.queue, 'writeBuffer', (b: Any, off: number, data: Any, dOff?: number, size?: number) => log.push(`w ${b.label} @${off} ${[...bytes(data, dOff, size)].join(',')}`));
  wrap(device, 'createShaderModule', (d: Any) => log.push(`module ${d.code}`));
  wrap(device, 'createComputePipeline', (d: Any) => {
    log.push(`pipeline ${d.label} ${d.compute.entryPoint}`);
    const layouts = d.layout?.bindGroupLayouts ?? [];
    pipelines.push({ label: d.label, storage: layouts.reduce((n: number, l: Any) => n + l.entries.filter((e: Any) => e.buffer && e.buffer.type !== 'uniform').length, 0) });
  });
  wrap(device, 'createBindGroup', (d: Any) => log.push(`bind ${d?.label ?? ''}`));
  const encoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = () => {
    const e = encoder();
    const begin = e.beginComputePass;
    e.beginComputePass = (d: Any) => {
      log.push(`begin ${d?.label}`);
      const p = begin(d);
      return {
        ...p,
        setPipeline: (x: Any) => log.push(`pipe ${x.entryPoint}`),
        dispatchWorkgroups: (x: number) => log.push(`d ${x}`),
        dispatchWorkgroupsIndirect: (_b: unknown, o: number) => log.push(`i ${o}`),
      };
    };
    return e;
  };
  return { device: device as GPUDevice, log, pipelines };
}

const sha = (log: string[]) => createHash('sha256').update(log.join('\n')).digest('hex');
const modules = (log: string[]) => log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7));

/** tests/self-collision.test.ts's scenario (from tests/cloth-strain-limit.test.ts), copied unchanged but for the cloth options. */
async function scenario(options: object, worldOptions: object = {}, storage = 8) {
  const { device, log, pipelines } = loggingDevice(storage);
  const world = await World.create({ clashFallback: 'serial', device, maxBodies: 4, maxParticles: 128, ...worldOptions });
  world.addBox({ size: [4, 0.2, 4], position: [0, -1, 0], fixed: true });
  const g = new THREE.PlaneGeometry(1, 1, 5, 5);
  const paint = Float32Array.from({ length: 36 }, (_, v) => (v % 6 < 3 ? 0.5 : 1));
  const cloth = world.addCloth(g, { stretch: 2e3, bend: 300, pins: [0, 5], paint: { stiffness: paint }, ...options })!;
  world.step();
  world.step();
  cloth.repaint({ stiffness: Float32Array.from({ length: 36 }, (_, v) => (v < 18 ? 2 : 1)) });
  cloth.setEnabled(false);
  world.step();
  cloth.setEnabled(true);
  world.step();
  const solver = world.solver as Any;
  const state = { meshCode: solver.meshContactCode, pairs: solver.pairCapacity, manifolds: solver.manifoldCapacity, storage: solver.storage.bufferCapacities() };
  world.destroy();
  return { log, pipelines, cloth, state };
}

// tests/self-collision.test.ts's pins (the default World's, and its opt-outs'), copied unchanged from main at e67df48
const MAIN = '94967ccad8f06baca23b3930b783070ae127e4aadadbdb770e943411c69f7b68';
const OPT_OUT = { stability: { updateGuard: false }, hullVertexContacts: false };
const DEFAULT = '0a1af8aa919ba95f151b92ba76e05b25505594fce881a6605a68afcc88dbaf54';
const HOLD = { contactOverflowGuard: 'hold' } as const;
const REWIND = '2eb1356bc209470d3a97331280483db3218c1b4b3106b9ac93b2771d51593669';

const MESH_MARKS = ['addMeshContact', 'dualMesh', 'meshCandidates', 'meshContacts', 'MESH_BIT'];

test('addCloth without selfContact makes, writes, compiles and dispatches what origin/main did, and no module holds mesh contact', async () => {
  const opt = await scenario({}, { ...OPT_OUT, ...HOLD });
  assert.equal(sha(opt.log), MAIN);
  assert.equal(sha((await scenario({}, HOLD)).log), DEFAULT);
  const plain = await scenario({});
  assert.equal(sha(plain.log), REWIND);
  for (const m of [...modules(opt.log), ...modules(plain.log)]) for (const mark of MESH_MARKS) assert.ok(!m.includes(mark), `a default module holds ${mark}`);
  assert.equal(plain.state.meshCode, false);
  assert.ok(!('meshCandidates' in plain.state.storage) && !('manifoldArity' in plain.state.storage), 'default capacities as before');
});

test('the rewrites apply once and refuse a module without their line', () => {
  const particle = 'fn addParticleContacts(acc: ptr<function, PAcc>, m: u32, i: u32) {\n  let mf = manifolds[m];\n';
  const on = meshParticlesWGSL(particle);
  assert.equal(on.split('fn addMeshContact(').length - 1, 1);
  assert.ok(on.indexOf('if (isMesh(manifolds[m]))') > on.indexOf('fn addParticleContacts('), 'the branch opens addParticleContacts');
  assert.throws(() => meshParticlesWGSL(on), /already holds mesh contact/);
  assert.throws(() => meshSolveWGSL(meshSolveWGSL('fn dualManifold(m: u32) {\n  let mf = manifolds[m];\n')), /already holds mesh contact/);
  assert.throws(() => meshParticlesWGSL(''), /0 times/);
  const dual = meshSolveWGSL('fn dualManifold(m: u32) {\n  let mf = manifolds[m];\n');
  assert.equal(dual.split('fn dualMesh(').length - 1, 1);
  assert.throws(() => meshSolveWGSL(''), /dualManifold 0 times/);
  assert.throws(() => meshTopologyWGSL(''), /endpoints4's last return 0 times/);
  assert.throws(() => meshTopologyWGSL('  return vec4i(e, -1, -1);\n}\n'), /adjKey and keyLess 0 times/);
});

test('addCloth with selfContact: the mesh passes and rows, every pipeline within the storage limit, pairs and adjacency sized for it', async () => {
  for (const storage of [8, 9]) {
    const { log, pipelines, cloth, state } = await scenario({ selfContact: 'triangles' }, {}, storage);
    assert.equal(cloth.selfContact, true);
    assert.equal(state.meshCode, true);
    const mods = modules(log);
    const count = (s: string) => mods.filter((m) => m.includes(s)).length;
    assert.ok(count('fn meshCandidates(') === 1 && count('fn meshContacts(') === 1, 'one candidate and one contacts module');
    // Every particle primal holds the rows once; the solve modules the dual once; the topology the four endpoints
    // (The modules compiled since: the World compiled its own before the cloth turned mesh contact on)
    const since = mods.slice(mods.findIndex((m) => m.includes('fn dualMesh(')));
    const particle = since.filter((m) => m.includes('fn addParticleContacts('));
    assert.ok(particle.length >= 1);
    for (const m of particle) assert.equal(m.split('fn addMeshContact(').length - 1, 1);
    const dual = since.filter((m) => m.includes('fn dualManifold('));
    assert.ok(dual.length >= 1);
    for (const m of dual) assert.equal(m.split('fn dualMesh(').length - 1, 1);
    assert.ok(mods.some((m) => m.includes('fn endpoints4(') && m.includes('return vec4i(e, i32(k.rB.x), i32(k.rB.y));')), 'topology with a mesh contact\'s four particles');
    // §16: its sort key names all four, so no two of a particle's rows tie
    const topology = mods.filter((m) => m.includes('fn sortAdjacency('));
    assert.ok(topology.some((m) => m.includes('fn adjKey(b: u32, id: u32) -> vec4u {') && m.includes('fn keyLess(a: vec4u, b: vec4u) -> bool {')), 'the four-word sort key');
    for (const m of topology.filter((t) => t.includes('-> vec4u {'))) assert.ok(m.includes('fn endpoints4('), 'the four-word key only with mesh contact');
    // No pipeline over 8 storage buffers (the contacts layout's ninth with hulls is the device's 9, as before)
    for (const p of pipelines) assert.ok(p.storage <= storage, `${p.label}: ${p.storage} storage buffers`);
    for (const label of ['meshTravel', 'meshCandidates', 'meshEdgeLength', 'meshHashClear', 'meshHashCount', 'meshHashScan', 'meshHashScatter', 'meshEdgeHash', 'meshContacts']) {
      assert.ok(pipelines.some((p) => p.label === label && p.storage <= 8), label);
    }
    // Pairs hold the candidates past the pairs, and manifolds fit under the pairs
    assert.ok(state.storage.meshCandidates >= 8 * 36 && state.storage.manifoldArity === 4, JSON.stringify(state.storage));
    assert.ok(state.pairs >= state.manifolds);
    assert.ok(log.some((l) => l.startsWith(`buf pairs ${(state.pairs + 1 + 3 * state.storage.meshCandidates) * 8} `)), 'the pairs buffer with the mesh region');
    // The passes every step, after the narrowphase, in order (edge–edge by the edge hash)
    const steps = log.filter((l) => l === 'pipe meshTravel').length;
    assert.equal(steps, 4, 'meshTravel in each of the 4 steps');
    const at = log.findIndex((l) => l === 'pipe meshTravel');
    assert.ok(log.lastIndexOf('pipe narrowphase', at) >= 0);
    const order = log.slice(at).filter((l) => l.startsWith('pipe mesh')).slice(0, 9);
    assert.deepEqual(order, ['pipe meshTravel', 'pipe meshCandidates', 'pipe meshEdgeLength', 'pipe meshHashClear', 'pipe meshHashCount', 'pipe meshHashScan', 'pipe meshHashScatter', 'pipe meshEdgeHash', 'pipe meshContacts']);
  }
});

test('reader audit: the modules that read contact points take the mesh branch before any point', async () => {
  const { log } = await scenario({ selfContact: 'triangles' });
  const mods = modules(log);
  const meshed = mods.filter((m) => m.includes('fn addMeshContact(') || m.includes('fn dualMesh('));
  assert.ok(meshed.length >= 2);
  for (const m of meshed) {
    if (m.includes('fn addParticleContacts(')) {
      const body = m.slice(m.indexOf('fn addParticleContacts('));
      assert.ok(body.indexOf('isMesh(') < body.indexOf('evalContact('), 'the particle primal: the mesh branch before the contact loop');
    }
    if (m.includes('fn dualManifold(')) {
      const body = m.slice(m.indexOf('fn dualManifold('));
      assert.ok(body.indexOf('isMesh(') < body.indexOf('evalContact('), 'the dual: the mesh branch before the contact loop');
    }
  }
  // The rigid primal reads contact points too, but a mesh manifold's four bodies are particles, so it is never in a
  // rigid body's list; the narrowphase's warm start (hashFind) matches (a, b) of rigid–particle or sphere pairs only,
  // and a mesh set is refused self-collision spheres; manifold reuse is forced off; contact events skip particle
  // pairs (no particle slot is watched). The reuse, asserted here: no step of a mesh contact World reuses manifolds.
  assert.ok(!log.includes('pipe reuseManifolds'));
});

test('refusals: spheres and triangles on one set, either way; a set without triangles; sleep', async () => {
  const { device } = loggingDevice();
  const world = await World.create({ device, maxBodies: 4, maxParticles: 128 });
  const g = new THREE.PlaneGeometry(1, 1, 3, 3);
  assert.throws(() => world.addCloth(g, { selfContact: 'triangles', selfCollision: true }), /selfContact or selfCollision, not both/);
  assert.throws(() => world.addCloth(g, { selfThickness: 0.01 }), /selfThickness is a distance above 0 \(m\), with selfContact/);
  assert.throws(() => world.addCloth(g, { selfContact: 'spheres' as Any }), /selfContact is 'triangles'/);
  const cloth = world.addCloth(g, { selfCollision: true })!;
  assert.throws(() => world.setSelfContact(cloth.set, { thickness: 0.004 }), /self-colliding/);
  world.setSelfCollision(cloth.set, false);
  world.setSelfContact(cloth.set, { thickness: 0.004 });
  assert.equal(cloth.selfContact, true);
  assert.throws(() => world.setSelfCollision(cloth.set, true), /vertex–triangle self-contact/);
  assert.throws(() => world.describe(), /vertex–triangle self-contact/);
  world.setSelfContact(cloth.set, null);
  assert.equal(cloth.selfContact, false);
  const loose = world.addParticles({ positions: new Float32Array(9), radius: 0.01 })!;
  assert.throws(() => world.setSelfContact(loose, { thickness: 0.004 }), /triangles are needed/);
  assert.throws(() => world.setSelfContact(loose, { thickness: 0.004, triangles: [0, 1, 3] }), /particle index triples within the set/);
  world.setSelfContact(loose, { thickness: 0.004, triangles: [0, 1, 2] });
  world.destroy();
  const asleep = await World.create({ device: loggingDevice().device, maxBodies: 4, maxParticles: 128, sleep: true });
  assert.throws(() => asleep.addCloth(g, { selfContact: 'triangles' }), /sleep/);
  asleep.destroy();
});

test('refusals: CCD and mesh contact, either way (an impact and a mesh contact share key bit 30)', async () => {
  const g = new THREE.PlaneGeometry(1, 1, 3, 3);
  const world = await World.create({ device: loggingDevice().device, maxBodies: 4, maxParticles: 128 });
  world.addCloth(g, { selfContact: 'triangles' });
  world.ccd = true;
  assert.throws(() => world.step(), /CCD is refused with mesh contact/);
  world.ccd = null;
  world.step();
  world.destroy();
  const fast = await World.create({ device: loggingDevice().device, maxBodies: 4, maxParticles: 128, ccd: true });
  assert.throws(() => fast.addCloth(g, { selfContact: 'triangles' }), /mesh contact is refused with CCD/);
  fast.step();
  assert.throws(() => fast.addCloth(g, { selfContact: 'triangles' }), /mesh contact is refused with CCD/);
  fast.destroy();
});

test('edgeRows (§20): independent is the default\'s text and buffer; defer and align read last step\'s rows in considerEdges, within 8 storage buffers', async () => {
  for (const pad of ['relative', 'directional'] as const) {
    assert.equal(meshCandidatesWGSL(pad, 'independent'), meshCandidatesWGSL(pad));
    assert.equal(meshContactsWGSL(0.1, pad, 'independent'), meshContactsWGSL(0.1, pad));
    assert.ok(!meshCandidatesWGSL(pad).includes('heldSide') && !meshContactsWGSL(0.1, pad).includes('MESH_FORCED'));
    for (const rows of ['defer', 'align'] as const) {
      const cand = meshCandidatesWGSL(pad, rows);
      assert.equal(cand.split('fn heldSide(').length - 1, 1, `${pad} ${rows}`);
      assert.equal(cand.split('heldSide(').length - 1, 2, `${pad} ${rows}: considerEdges calls it once`);
      assert.ok(cand.includes('@group(0) @binding(7) var<storage, read_write> table'), 'the hash table');
      assert.equal(cand.split('MESH_FORCED_BIT |').length - 1, rows === 'align' ? 1 : 0);
      assert.equal(cand.split('MESH_EDGE_BIT | forced | E.index').length - 1, rows === 'align' ? 1 : 0);
      const cont = meshContactsWGSL(0.1, pad, rows);
      if (rows === 'defer') assert.equal(cont, meshContactsWGSL(0.1, pad), 'defer leaves meshContacts as it is');
      else assert.equal(cont.split('(e2.x & 268435456u) != 0u').length - 1, 1, 'align: the forced side, once');
    }
  }
  const header = (log: string[]) => {
    const w = log.find((l) => l.startsWith('w mesh contact 3d @0 '))!.slice('w mesh contact 3d @0 '.length).split(',').map(Number);
    return new Uint32Array(Uint8Array.from(w).buffer);
  };
  const plain = loggingDevice();
  const w0 = await World.create({ clashFallback: 'serial', device: plain.device, maxBodies: 4, maxParticles: 128 });
  w0.addCloth(new THREE.PlaneGeometry(1, 1, 5, 5), { selfContact: 'triangles' });
  w0.step();
  const words0 = header(plain.log);
  assert.equal(words0[20], 0, 'no region by default');
  w0.destroy();
  for (const rows of ['defer', 'align'] as const) {
    const { device, log, pipelines } = loggingDevice();
    const world = await World.create({ clashFallback: 'serial', device, maxBodies: 4, maxParticles: 128 });
    (world.solver as Any).meshEdgeRows = rows;
    world.addCloth(new THREE.PlaneGeometry(1, 1, 5, 5), { selfContact: 'triangles' });
    world.step();
    world.step();
    const stage = (world.solver as Any).meshContact;
    assert.equal(stage.edgeRows, rows);
    const words = header(log);
    // The default's words, then two triangle indices an edge past them
    assert.equal(words.length, words0.length + 2 * stage.edges);
    assert.equal(words[20], words0.length);
    for (let i = 0; i < words0.length; i++) if (i !== 20) assert.equal(words[i], words0[i], `word ${i}`);
    const region = words.subarray(words0.length);
    const tris = [...region].filter((t) => t !== 0xffffffff);
    // A 5 × 5 grid: 50 triangles, each on 3 edges
    assert.equal(tris.length, 150);
    for (const label of ['meshTravel', 'meshCandidates', 'meshEdgeHash']) assert.ok(pipelines.some((p) => p.label === label && p.storage === 7), `${label}: 7 storage buffers`);
    for (const p of pipelines) assert.ok(p.storage <= 8, `${p.label}: ${p.storage}`);
    world.destroy();
  }
  const bad = await World.create({ device: loggingDevice().device, maxBodies: 4, maxParticles: 128 });
  (bad.solver as Any).meshEdgeRows = 'skip';
  assert.throws(() => bad.addCloth(new THREE.PlaneGeometry(1, 1, 3, 3), { selfContact: 'triangles' }), /edgeRows is 'independent', 'defer' or 'align', not skip/);
  bad.destroy();
});

test('pad (§15): relative is the default\'s text; speed and directional rewrite each candidate test and row filter once', async () => {
  assert.equal(meshCandidatesWGSL(), MESH_CANDIDATES_WGSL);
  assert.equal(meshCandidatesWGSL('relative'), MESH_CANDIDATES_WGSL);
  assert.equal(meshContactsWGSL(0.1, 'relative'), meshContactsWGSL(0.1));
  assert.ok(!MESH_CANDIDATES_WGSL.includes('ownPad') && !meshContactsWGSL(0.1).includes('ownPad'));
  for (const pad of ['directional'] as const) {
    const cand = meshCandidatesWGSL(pad);
    const cont = meshContactsWGSL(0.1, pad);
    assert.equal(cand.split('fn ownPad(').length - 1, 1, pad);
    assert.equal(cand.split('ownPad(').length - 1, 3, `${pad}: consider and considerEdges`);
    assert.equal(cont.split('ownPad(').length - 1, 3, `${pad}: meshContact and meshEdgeContact`);
    assert.equal(cont.split('!(gap <= own)').length - 1, 2, `${pad}: both filters keep the own pad's rows`);
    assert.equal(cont.split('prevManifolds[pm].geo.xyz').length - 1, 1, `${pad}: the boundary row's side`);
    assert.ok(cand.includes('dot(b0, dir)'), pad);
  }
  const { device, log } = loggingDevice();
  const world = await World.create({ clashFallback: 'serial', device, maxBodies: 4, maxParticles: 128 });
  (world.solver as Any).meshPad = 'directional';
  world.addCloth(new THREE.PlaneGeometry(1, 1, 5, 5), { selfContact: 'triangles' });
  world.step();
  assert.equal((world.solver as Any).meshContact.pad, 'directional');
  assert.ok(modules(log).some((m) => m.includes('fn meshCandidates(') && m.includes('fn ownPad(')), 'the directional candidates module');
  world.destroy();
  const bad = await World.create({ device: loggingDevice().device, maxBodies: 4, maxParticles: 128 });
  (bad.solver as Any).meshPad = 'own';
  assert.throws(() => bad.addCloth(new THREE.PlaneGeometry(1, 1, 3, 3), { selfContact: 'triangles' }), /pad is 'relative' or 'directional'/);
  (bad.solver as Any).meshPad = 'speed';
  assert.throws(() => bad.addCloth(new THREE.PlaneGeometry(1, 1, 3, 3), { selfContact: 'triangles' }), /pad is 'relative' or 'directional', not speed/);
  bad.destroy();
});
