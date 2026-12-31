// Heightfields (STE-3343 WC-8, docs/WORLD_COLLIDERS_DESIGN.md §2, §7.2, cases 10 and 11), with no GPU:
//   - prepareHeightfield: its refusals, u16 quanta (and the switch to f32 past 1 mm), f32 heights, the box;
//   - packHeightfieldRecord: every header word, the packed quanta and f32 heights, the hole bitset;
//   - the on-the-fly active edges (heightfieldTriangleFlags, the f64 twin of the GPU's) equal the mesh cook's flags
//     on the same triangles, and heightfieldQueryMesh's BVH finds exactly the brute-force candidates;
//   - on a recording fake device (the pattern of tests/mesh-variant.test.ts): a World with static meshes and no
//     heightfield makes, writes, compiles and dispatches what origin/main (6eafcf6) did (SHA-256 pinned there);
//     the first heightfield compiles geometryContacts' heightfield variant and nothing else (after a mesh) or the
//     geometry path with it (without), and the heightfield raycast variant on the next raycast; the refusals,
//     the warnings and capabilities.heightfields.
// GPU behaviour is in tests-gpu/heightfield.gpu.test.ts.

import { beforeProjection } from './helpers/contact-text.ts';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { World, type BodyState, type WorldOptions } from '../src/lib/world.ts';
import { makeRaycastWGSL } from '../src/avbd3d/gpu/raycast.ts';
import { makeBroadphaseWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { emitStagedWGSL, geometryArgsWGSL, geometryContactsWGSL, makeGeometryContactsWGSL } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { solidHeightfieldsWGSL } from '../src/avbd3d/gpu/wgsl-solid-heightfields.ts';
import { GEOMETRY_KIND, HEIGHTFIELD_FLAG_F32, HEIGHTFIELD_HEADER, heightfieldRecordVec4s, packHeightfieldRecord } from '../src/avbd3d/gpu/geometry-buffer.ts';
import { cookTriangleMesh, meshBoxCandidates, triangleBounds } from '../src/queries/mesh-cook.ts';
import { heightfieldQueryMesh, heightfieldTriangleFlags, heightfieldTriangles, prepareHeightfield, type Heightfield } from '../src/queries/heightfield.ts';
import { gridMesh, random } from './helpers/meshes.ts';
import { INDIRECT } from './helpers/dispatch.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };
const sha = (text: string): string => createHash('sha256').update(beforeProjection(text)).digest('hex');

/** Logs every buffer, write (with its bytes), module, layout, pipeline, bind group, clear and dispatch (as tests/mesh-variant.test.ts). */
function fakeDevice(storage = 8) {
  const log: string[] = [];
  const modules: string[] = [];
  const bytes = (data: Any, dOff = 0, size?: number) => {
    const unit = ArrayBuffer.isView(data) ? (data as Any).BYTES_PER_ELEMENT ?? 1 : 1;
    const u = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
    return u.slice(dOff * unit, size === undefined ? undefined : (dOff + size) * unit);
  };
  const pass = {
    setPipeline: (p: Any) => log.push(`pipe ${p.entryPoint}`),
    setBindGroup: (i: number) => log.push(`group ${i}`),
    dispatchWorkgroups: (x: number, y?: number) => log.push(`d ${x}${y === undefined ? '' : ` ${y}`}`),
    dispatchWorkgroupsIndirect: (_b: unknown, o: number) => log.push(`i ${o}`),
    writeTimestamp() {},
    end() {},
  };
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: storage, ...LIMITS },
    features: new Set<string>(),
    lost: new Promise(() => undefined),
    queue: {
      writeBuffer(b: Any, off: number, data: Any, dOff?: number, size?: number) {
        log.push(`w ${b.label} @${off} ${[...bytes(data, dOff, size)].join(',')}`);
      },
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    createBuffer(d: GPUBufferDescriptor) {
      log.push(`buf ${d.label} ${d.size} ${d.usage}`);
      return { label: d.label ?? '', size: d.size, usage: d.usage, destroy() {}, getMappedRange: () => new ArrayBuffer(d.size), unmap() {}, mapAsync: () => new Promise(() => undefined) };
    },
    createBindGroupLayout: (d: Any) => (log.push(`layout ${d.label} ${JSON.stringify(d.entries)}`), { label: d.label ?? '', entries: [...d.entries] }),
    createPipelineLayout: (d: Any) => ({ bindGroupLayouts: [...d.bindGroupLayouts] }),
    createShaderModule: (d: Any) => (log.push(`module ${d.code}`), modules.push(d.code), { code: d.code }),
    createComputePipeline: (d: Any) => {
      log.push(`pipeline ${d.label} ${d.compute.entryPoint}`);
      return { label: d.label, entryPoint: d.compute.entryPoint, module: d.compute.module, getBindGroupLayout: () => ({}) };
    },
    createBindGroup: (d: Any) => (log.push(`bind ${d.label ?? ''}`), {}),
    createQuerySet: () => ({ destroy() {} }),
    createCommandEncoder: () => ({
      clearBuffer: (b: Any, o?: number, s?: number) => log.push(`clear ${b.label} ${o} ${s}`),
      copyBufferToBuffer() {},
      resolveQuerySet() {},
      finish: () => ({}),
      beginComputePass: (d: Any) => (log.push(`begin ${d?.label}`), pass),
    }),
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  return { device: device as GPUDevice, log, modules };
}

/** A bumpy grid: two waves and a ridge, so creases are convex, concave and flat. */
function bumpy(rows: number, columns: number, amplitude = 0.4, seed = 3): number[] {
  const rand = random(seed);
  const phase = [rand() * 6, rand() * 6];
  return Array.from({ length: rows * columns }, (_, s) => {
    const i = Math.floor(s / columns), j = s % columns;
    return amplitude * (Math.sin(0.7 * j + phase[0]) * Math.cos(0.5 * i + phase[1]) + (j === Math.floor(columns / 2) ? 0.6 : 0));
  });
}

// --- prepareHeightfield and the record -----------------------------------------------------------------------

test('prepareHeightfield refuses bad grids, quantises to u16 (f32 past 1 mm) and centres the box', () => {
  const ok = { heights: [0, 1, 2, 3], rows: 2, columns: 2, size: [2, 2] as [number, number] };
  for (const [bad, pattern] of [
    [{ rows: 1 }, /rows/], [{ rows: 1026 }, /rows/], [{ columns: 2.5 }, /columns/],
    [{ heights: [0, 1, 2] }, /heights/], [{ heights: [0, 1, NaN, 3] }, /finite/], [{ heights: [0, 1, 1e39, 3] }, /finite/],
    [{ size: [0, 2] }, /size/], [{ size: [2] }, /size/], [{ holes: [0, 0] }, /holes/], [{ holes: [1] }, /every cell/],
    [{ precision: 'f16' }, /precision/],
  ] as [Any, RegExp][]) assert.throws(() => prepareHeightfield({ ...ok, ...bad }, 'addHeightfield'), (e: Error) => e instanceof RangeError && pattern.test(e.message) && e.message.startsWith('addHeightfield: '), JSON.stringify(bad));

  // u16: a 10 m range, quanta of 0.15 mm; every local height within half a quantum (plus f32) of the input's
  const rows = 17, columns = 23;
  const heights = bumpy(rows, columns, 5);
  const hf = prepareHeightfield({ heights, rows, columns, size: [11, 8] });
  const min = Math.min(...heights), max = Math.max(...heights);
  assert.equal(hf.precision, 'u16');
  assert.equal(hf.promoted, false);
  assert.deepEqual(hf.center, [0, (min + max) / 2, 0]);
  const quantum = (max - min) / 65535;
  let worst = 0;
  heights.forEach((h, s) => { worst = Math.max(worst, Math.abs(hf.local[s] + hf.center[1] - h)); });
  assert.ok(worst <= quantum / 2 + 1e-6, `u16 heights within ${worst} of the input (quantum ${quantum})`);
  assert.equal(hf.local[heights.indexOf(min)], Math.fround(min - hf.center[1]));
  assert.deepEqual([hf.boxMin[0], hf.boxMax[0], hf.boxMin[2], hf.boxMax[2]], [-5.5, 5.5, -4, 4]);
  assert.equal(hf.xs[columns - 1], 5.5);
  // f32 kept as given (less the centre); a 70 m range switches to f32 without precision, not with 'u16'
  const f = prepareHeightfield({ heights, rows, columns, size: [11, 8], precision: 'f32' });
  assert.equal(f.quanta, null);
  heights.forEach((h, s) => assert.equal(f.local[s], Math.fround(h - f.center[1])));
  const tall = heights.map((h) => 7 * h);
  assert.deepEqual([prepareHeightfield({ heights: tall, rows, columns, size: [11, 8] }).precision, prepareHeightfield({ heights: tall, rows, columns, size: [11, 8] }).promoted], ['f32', true]);
  assert.equal(prepareHeightfield({ heights: tall, rows, columns, size: [11, 8], precision: 'u16' }).precision, 'u16');
  // A flat field: one quantum of 0, every height the centre
  const flat = prepareHeightfield({ heights: new Array(9).fill(2), rows: 3, columns: 3, size: [2, 2] });
  assert.deepEqual([...flat.local], new Array(9).fill(0));
  assert.deepEqual(flat.center, [0, 2, 0]);
});

test('packHeightfieldRecord writes the header, the packed heights and the hole bitset', () => {
  const rows = 13, columns = 9;
  const holes = Array.from({ length: (rows - 1) * (columns - 1) }, (_, c) => +(c % 7 === 3));
  for (const precision of ['u16', 'f32'] as const) {
    const hf = prepareHeightfield({ heights: bumpy(rows, columns), rows, columns, size: [4, 6], holes, precision });
    const words = packHeightfieldRecord(hf);
    const floats = new Float32Array(words.buffer);
    const f32 = precision === 'f32';
    assert.equal(words.length, 4 * heightfieldRecordVec4s(rows, columns, f32, true));
    const H = HEIGHTFIELD_HEADER;
    assert.deepEqual([words[H.kind], words[H.rows], words[H.columns], words[H.heightsOffset]], [GEOMETRY_KIND.HEIGHTFIELD, rows, columns, 4]);
    assert.equal(words[H.holesOffset], 4 + Math.ceil((rows * columns) / (f32 ? 4 : 8)));
    assert.equal(words[H.flags], f32 ? HEIGHTFIELD_FLAG_F32 : 0);
    assert.equal(words[H.flags] & 1, 0, 'never double-sided');
    assert.deepEqual([floats[H.heightOffset], floats[H.heightScale], floats[H.cellX], floats[H.cellZ]], [hf.heightOffset, hf.heightScale, hf.cell[0], hf.cell[1]]);
    assert.deepEqual([...floats.slice(H.boxMin, H.boxMin + 3), ...floats.slice(H.boxMax, H.boxMax + 3)], [...hf.boxMin, ...hf.boxMax]);
    // Each sample read back as the GPU reads it (hfHeight) is the local height
    for (let s = 0; s < rows * columns; s++) {
      const y = f32 ? floats[16 + s] : Math.fround(floats[H.heightOffset] + Math.fround(floats[H.heightScale] * ((words[16 + (s >> 1)] >>> ((s & 1) * 16)) & 0xffff)));
      assert.equal(y, hf.local[s], `sample ${s}`);
    }
    const at = 4 * words[H.holesOffset];
    holes.forEach((h, c) => assert.equal((words[at + (c >> 5)] >>> (c & 31)) & 1, h, `cell ${c}`));
  }
  // No holes: no bitset, offset 0
  const plain = prepareHeightfield({ heights: bumpy(rows, columns), rows, columns, size: [4, 6] });
  assert.equal(packHeightfieldRecord(plain)[HEIGHTFIELD_HEADER.holesOffset], 0);
  assert.equal(packHeightfieldRecord(plain).length, 4 * heightfieldRecordVec4s(rows, columns, false, false));
});

// --- Active edges and the query mesh ------------------------------------------------------------------------

/** Cook the heightfield's own triangles (weld 0: shared samples are the same numbers) and map the cook back to ids. */
function cookOf(hf: Heightfield) {
  const { positions, indices, ids } = heightfieldTriangles(hf);
  const cook = cookTriangleMesh({ positions, indices }, { weld: 0 });
  const byId = new Map<number, number>();
  for (let t = 0; t < cook.triangleCount; t++) byId.set(ids[cook.sourceTriangle[t]], t);
  return { cook, byId };
}

test('the on-the-fly active edges and vertices equal the mesh cook\'s flags for the same triangles (holes, border, creases)', () => {
  const rows = 21, columns = 26;
  const cells = (rows - 1) * (columns - 1);
  const rand = random(9);
  const holes = Array.from({ length: cells }, () => +(rand() < 0.06));
  let active = 0, total = 0;
  for (const [name, heights, h] of [
    ['bumpy, holes', bumpy(rows, columns, 0.6), holes],
    ['bumpy', bumpy(rows, columns, 0.25, 5), undefined],
    ['flat', new Array(rows * columns).fill(0), undefined],
    ['tilted plane', Array.from({ length: rows * columns }, (_, s) => 0.3 * (s % columns) - 0.1 * Math.floor(s / columns)), holes],
  ] as [string, number[], number[] | undefined][]) {
    const hf = prepareHeightfield({ heights, rows, columns, size: [12, 10], holes: h, precision: 'f32' });
    const { cook, byId } = cookOf(hf);
    const query = heightfieldQueryMesh(hf);
    assert.equal(cook.triangleCount, hf.triangles, `${name}: no triangle dropped by the cook`);
    for (let t = 0; t < query.triangleCount; t++) {
      const id = query.sourceTriangle[t];
      const mine = heightfieldTriangleFlags(hf, id);
      const theirs = cook.triangles[4 * byId.get(id)! + 3];
      assert.equal(mine, theirs, `${name}: triangle ${id} flags ${mine.toString(2)} against the cook's ${theirs.toString(2)}`);
      assert.equal(query.triangles[4 * t + 3], mine, `${name}: the query mesh's flags`);
      total++;
      if (mine & 7) active++;
    }
    if (name === 'flat' || name === 'tilted plane') {
      // A plane's only active edges are its border's (and the holes' sides)
      assert.equal(query.report.activeEdges, query.report.boundaryEdges, `${name}: only border edges active`);
    }
  }
  assert.ok(active > 100 && active < total, `${active} of ${total} triangles with an active edge`);
});

test('heightfieldQueryMesh: its BVH finds exactly the triangles whose boxes touch a query box, and ids are the heightfield\'s', () => {
  const rows = 40, columns = 33;
  const rand = random(21);
  const holes = Array.from({ length: (rows - 1) * (columns - 1) }, () => +(rand() < 0.1));
  const hf = prepareHeightfield({ heights: bumpy(rows, columns, 1.2), rows, columns, size: [30, 40], holes });
  const mesh = heightfieldQueryMesh(hf);
  assert.equal(mesh.triangleCount, hf.triangles);
  assert.ok(mesh.report.depth <= 32);
  const box = new Float64Array(6);
  for (let q = 0; q < 500; q++) {
    const c = [(rand() - 0.5) * 32, (rand() - 0.5) * 3, (rand() - 0.5) * 42];
    const e = [rand() * 3, rand() * 2, rand() * 3];
    const lo = c.map((v, k) => v - e[k]), hi = c.map((v, k) => v + e[k]);
    const brute: number[] = [];
    for (let t = 0; t < mesh.triangleCount; t++) {
      triangleBounds(mesh, t, box);
      if ([0, 1, 2].every((k) => box[k] <= hi[k] && box[3 + k] >= lo[k])) brute.push(t);
    }
    assert.deepEqual(meshBoxCandidates(mesh, lo, hi), brute);
  }
  // Ids: every solid cell's two triangles, once
  const ids = [...mesh.sourceTriangle].sort((a, b) => a - b);
  const expected: number[] = [];
  for (let c = 0; c < (rows - 1) * (columns - 1); c++) if (!holes[c]) expected.push(2 * c, 2 * c + 1);
  assert.deepEqual(ids, expected);
});

// --- Shaders on a fake device (case 11) -------------------------------------------------------------------------

const floor = () => gridMesh(4, 4, 1);
const field = () => ({ heights: bumpy(9, 9), rows: 9, columns: 9, size: [8, 8] as [number, number] });

/** A World's life with static meshes and no heightfield: meshes added, stepped, cast at, removed and added again. */
async function meshWorld(storage: number, extra: Partial<WorldOptions> = {}) {
  const f = fakeDevice(storage);
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
  const world = await World.create({ clashFallback: 'serial', device: f.device, maxBodies: 32, maxParticles: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addSphere({ radius: 0.2, position: [0, 1, 0] });
  const mesh = world.addStaticMesh(floor(), { position: [0, 0.01, 0] })!;
  world.addParticles({ positions: [0, 2, 0, 0.1, 2, 0], radius: 0.02 });
  world.step();
  void world.raycasts([{ origin: [0, 5, 0], direction: [0, -1, 0] }]);
  world.addCapsule({ radius: 0.1, halfLength: 0.3, position: [-2, 1, 0] });
  world.step({ reuseManifolds: true });
  mesh.remove();
  world.addStaticMesh(floor(), { position: [0, -2, 0], doubleSided: true });
  world.update(2 / 60);
  void world.raycast([0, 5, 0], [0, -1, 0]);
  world.destroy();
  return f;
}

/**
 * SHA-256 and length of the mesh World's log on origin/main at 4726509 (no heightfield code), computed on a
 * checkout of that commit. (First pinned from 6eafcf6, the branch's base; re-pinned from main after merging it,
 * which added capsule-mesh contacts and sleeping, not from this branch.)
 * Re-recorded 2026-12-04 (STE-3343), "capsule mesh query uses the capsule's own turned box, lead-authorised": the log
 * carries geometryContacts' capsule module, one line of which changes. The old values, which the old capsule text
 * still reproduces: 8: '969f31efb3f3ad17c3022de0e49da939bdfbf0c8deaec0ed5db52db255f4b90d',
 * 9: '73a307ff1d593dd707e9aab0b23fa1ae0d3746fad180b07a1b60a1c6f0d1c734' (2585 entries each).
 */
// STE-4444, 2026-12-30. Mesh logs with local anchors. Old values by storage limit, opt-out, hold and rewind.
// Previous at 7923f257 in test order: 610feb9f, 91f3037b, 208311c2, 7d785d30, 36b65127, 67b03050.
const MAIN_MESH_FINGERPRINTS: Record<number, [string, number]> = {
  // Re-recorded 2026-12-04, lead-authorised (STE-3729): the geometry args buffer gained COPY_SRC, which the log
  // records; simulation results unchanged. Old values: 8: 'b91bf9bc772f84810800b8a8930fe70a202a838fe8cdcfe9ff37ffc05a6d7e4b',
  // 9: '7a65d73ec78c24ac78b63dd34643cb5db2a518f91347ba35a8ed04faecfb5fb0'.
  8: ['4002bf0a6a248687a0fd34b75ebbc37ca4e9a691910dcdfe975d093f7590bc1b', 2567], // until 2026-12-30 (STE-3003, scan pipelines once per device): 9e4533e0a17190f4f4a0af16d0f0725031601568ef072d7c4dec9ef0c58501fd, 2587 // until 2026-12-08 (STE-3773, moving support default): ab67e08aa10f1ed9b1ef1221cc58d7e4bd851f73c9c7a791d70670e7a618d945, 2585 // until 2026-12-08 (STE-3768, pending colour search): 5c40e8eb62977269c5815e10f90a466d1538b7245470d2611964b292e629de41 // until 2026-12-06 (STE-3768, adjacency sort): d14e4da700f1469c0ade3be0204271b289972f08d693824ad99ba2ec36883ec2
  9: ['d11e6e00e5f231b49fd95bf4004abf472070fa537b059d83a4b2011b82b6bbc8', 2567], // until 2026-12-30 (STE-3003, scan pipelines once per device): a4b01c135cbb602fc6c7a07b1033ea2e50d3dafa8ed7d8d2384896d020379372, 2587 // until 2026-12-08 (STE-3773, moving support default): f91fbe3ed8a9031624c88fb52ef84c6fac90d4e5cd4de1f39c958bf22775cf46, 2585 // until 2026-12-08 (STE-3768, pending colour search): 19c84d6b34569cd7dcad06388e616cb0d53dc6457152b43fe6c487e682cb505e // until 2026-12-06 (STE-3768, adjacency sort): 6e34fe50157a07149c26d868d2c5374910b4f2a187de3c27269e01a54f21aac2
};

/**
 * 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702. MAIN_MESH_FINGERPRINTS
 * are now those of the update guard's and hull vertex contacts' opt-outs (OPT_OUT, asserted to reproduce them
 * exactly); these are the default World's, whose solve and particle modules hold the guard's lines.
 */
const OPT_OUT = { stability: { updateGuard: false }, hullVertexContacts: false };
const DEFAULT_MESH_FINGERPRINTS: Record<number, [string, number]> = {
  // Re-recorded 2026-12-04, lead-authorised (STE-3729): the geometry args buffer gained COPY_SRC, which the log
  // records; simulation results unchanged. Old values: 8: '54833106d50a8535c02c93ad16b1ec3b4ae3974c1ff03830083d1bde81193c9f',
  // 9: '037f27940199f471e16a0224c5b135e3e3c060115568361e898945845f692c78'.
  8: ['d94a674f8660e1dbe9ea97cc3c684a2e08845495d2ddf92b70c6af1e19a88f16', 2567], // until 2026-12-30 (STE-3003, scan pipelines once per device): 8f52ec089f83b004f221ed13ee8ade0ec0bd99b96253550b8240371f6750e8d2, 2587 // until 2026-12-08 (STE-3773, moving support default): 64c92fb4d8f9e34453a78644420a1c25a45b7474aa4955651cd58bcecc83610a, 2585 // until 2026-12-08 (STE-3768, pending colour search): 4df690cb7b1681ffdbe967227138fcfc5c6524a55d77f45b3847b2879417ae5c // until 2026-12-06 (STE-3768, adjacency sort): 1f1f42f6e5194e70d1842868f4990e53c1ea4cd700f439afec118c46bbcf32b1
  9: ['75ddbf98fad57f2cda2f4e1e960bc182653ebf9aedd66bc0e585e3a6669b4700', 2567], // until 2026-12-30 (STE-3003, scan pipelines once per device): e8038d7bcab2ebaf419332c3554831b3b3cd4b8241554af4c5bbb84684e57786, 2587 // until 2026-12-08 (STE-3773, moving support default): c61bafe166635744d5a4de2480456b9794cb2f3fda95d9df7ba9cc9a49f4e100, 2585 // until 2026-12-08 (STE-3768, pending colour search): eb5bec713f3df2b757e84c8bb80e5df936b9367d295a548b8cc76b7551e523fd // until 2026-12-06 (STE-3768, adjacency sort): 017042d733db97c2577cbf05ff864dc1a4294fa494e09e3370fcb665a303f77d
};

/**
 * 2026-12-04, lead-authorised: overflow guard 'rewind' by default (adaptive storage without sleep), STE-3729. The pins
 * above are now those of its opt-out (HOLD, asserted to reproduce them exactly); these are the default World's, whose
 * guard also rewinds colours and contacts.
 */
const HOLD = { contactOverflowGuard: 'hold' } as const;
const REWIND_MESH_FINGERPRINTS: Record<number, [string, number]> = {
  // Re-recorded 2026-12-04, lead-authorised (STE-3729): the geometry args buffer gained COPY_SRC, which the log
  // records; simulation results unchanged. Old values: 8: 'd60132af7175e211883c478227228c7fcc2b078a01d25f8a28b129cf8d95f3c8',
  // 9: '56d9f08c7493a7bc0288c98dead6c9fdc8f6599886333a0e5ec1e297224a30b4'.
  8: ['0ff4f31e452cbba78702bd0890913acd9c507d8d24a21b8cedf833a2cff3e1e1', 2587], // until 2026-12-30 (STE-3003, scan pipelines once per device): b8a87c2efe7555ccd5ce53c09d17bc4e9a24d031325ffe3c120897855cac22d7, 2607 // until 2026-12-08 (STE-3773, moving support default): cd9c7a261f3657b669a47d5061ff84cdd02462cc8b3bb5c7f8d4ae1c86f8b0e6, 2605 // until 2026-12-08 (STE-3768, pending colour search): 22ebf5a1bef9fce19749ea2d917693931e3b7553fb06da8b5aaaaa5b7aeb9ced // until 2026-12-06 (STE-3768, adjacency sort): c1253392fc9aaca2b0966dd858c0197adab62b1cda09fb63b973c9ce9d243327
  9: ['98055c8b165eb515bdd34d106b954e8fcc72d1bfecfdf31e6b08ff40b9354471', 2587], // until 2026-12-30 (STE-3003, scan pipelines once per device): 9b837a048229436791b107cccd72c316e37bf5d33da0227a559a66a86c2c9352, 2607 // until 2026-12-08 (STE-3773, moving support default): a45aae4a6eb04f90d3b9f3cd46312198db105b1f91d49854a56d942cdeb35f05, 2605 // until 2026-12-08 (STE-3768, pending colour search): 82fcc1e5df11590e1abd796a687722b3283be669a197d26279ef796c2787080b // until 2026-12-06 (STE-3768, adjacency sort): 4b3261c8ba9b5430cf2125f85561981f5ae25938e8a11a74a0a75983d3b98889
};

test('a World with static meshes and no heightfield makes, writes, compiles and dispatches what origin/main did (case 11)', async () => {
  for (const storage of [8, 9]) {
    const { log } = await meshWorld(storage, { ...OPT_OUT, ...HOLD, ...INDIRECT });
    assert.deepEqual((await meshWorld(storage, { ...OPT_OUT, ...HOLD, ...INDIRECT })).log, log, 'deterministic');
    assert.deepEqual([sha(log.join('\n')), log.length], MAIN_MESH_FINGERPRINTS[storage], `${storage} storage buffers`);
    const held = (await meshWorld(storage, { ...HOLD, ...INDIRECT })).log;
    assert.deepEqual([sha(held.join('\n')), held.length], DEFAULT_MESH_FINGERPRINTS[storage], `${storage} storage buffers, hold`);
    const plain = (await meshWorld(storage, INDIRECT)).log;
    assert.deepEqual((await meshWorld(storage, INDIRECT)).log, plain, 'default: deterministic');
    assert.deepEqual([sha(plain.join('\n')), plain.length], REWIND_MESH_FINGERPRINTS[storage], `${storage} storage buffers, default`);
  }
});

const traceModules = (modules: string[]) => modules.filter((code) => code.includes('fn trace('));

test('the first heightfield compiles geometryContacts\' heightfield variant (and the geometry path if it is the first geometry), then the raycast variant', async () => {
  // After a mesh: only geometryContacts again, as its variant, on the same layout (no new bind group layout)
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 32 });
  world.addSphere({ radius: 0.2, position: [0, 1, 0] });
  world.addStaticMesh(floor());
  world.step();
  void world.raycast([0, 5, 0], [0, -1, 0]);
  assert.equal(world.capabilities.heightfields, true);
  assert.equal(world.solver.hasHeightfields, false);
  assert.ok(!f.modules.some((code) => code.includes('HEIGHTFIELD_KIND')), 'no heightfield code before a heightfield');
  const before = f.modules.length;
  const layouts = f.log.filter((l) => l.startsWith('layout ')).length;
  const hf = world.addHeightfield({ ...field(), position: [0, -3, 0] })!;
  assert.equal(hf.shape, 'heightfield');
  assert.equal(hf.fixed, true);
  assert.deepEqual(f.modules.slice(before), [makeGeometryContactsWGSL(false, true)]);
  assert.equal(f.log.filter((l) => l.startsWith('layout ')).length, layouts, 'no layout made');
  assert.equal(world.solver.hasHeightfields, true);
  world.step();
  void world.raycast([0, 5, 0], [0, -1, 0]);
  // (The first raycast came after the mesh: the geometry variant)
  assert.deepEqual(traceModules(f.modules), [makeRaycastWGSL(false, true), makeRaycastWGSL(false, true, true)]);
  // A second heightfield, and a mesh after them, compile nothing
  const settled = f.modules.length;
  world.addHeightfield({ ...field(), position: [20, 0, 0], holes: new Array(64).fill(0).map((_, c) => +(c === 9)) });
  world.addStaticMesh(floor(), { position: [0, 5, 0] });
  world.step();
  void world.raycast([0, 5, 0], [0, -1, 0]);
  assert.deepEqual(f.modules.slice(settled).filter((code) => code.includes('C_GEOMETRY_PAIRS') || code.includes('fn trace(')), []);
  hf.remove();
  world.step();
  world.destroy();

  // First geometry: the four geometry modules with the variant in place of the mesh-only geometryContacts
  for (const particles of [false, true]) {
    const h = fakeDevice(8);
    const w = await World.create({ device: h.device, maxBodies: 32, ...(particles ? { maxParticles: 8 } : {}) });
    w.addSphere({ radius: 0.2, position: [0, 1, 0] });
    w.step();
    const n = h.modules.length;
    w.addHeightfield(field());
    assert.deepEqual(h.modules.slice(n), [makeBroadphaseWGSL(particles, false, true), geometryArgsWGSL, makeGeometryContactsWGSL(false, true), emitStagedWGSL]);
    assert.ok(!h.modules.includes(geometryContactsWGSL), 'not the mesh-only module');
    w.step();
    const step = h.log.slice(h.log.lastIndexOf('begin avbd3d step')).filter((l) => l.startsWith('pipe '));
    const order = ['geometryPairArgs', 'narrowphase', 'geometryContacts', 'stagedArgs', 'emitStaged'].map((e) => step.indexOf(`pipe ${e}`));
    assert.ok(order.every((k, i) => k >= 0 && (i === 0 || k > order[i - 1])), `dispatch order ${order}`);
    void w.raycast([0, 5, 0], [0, -1, 0]);
    assert.deepEqual(traceModules(h.modules), [makeRaycastWGSL(false, true, true)]);
    w.destroy();
  }
});

test('addHeightfield refuses what static meshes refuse, checks its grid changing nothing, and a heightfield refuses moves and sensing', async () => {
  const fixed = await World.create({ device: fakeDevice(9).device, maxBodies: 16, storage: { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } });
  assert.equal(fixed.capabilities.heightfields, false);
  assert.throws(() => fixed.addHeightfield(field()), /adaptive storage/);
  fixed.destroy();

  const backend = { prepare() {}, encode() {}, destroy() {} } as Any;
  const world = await World.create({ device: fakeDevice(8).device, maxBodies: 16 });
  for (const [bad, pattern] of [
    [{ rows: 1 }, /rows/], [{ heights: [1, 2] }, /heights/], [{ sensor: true }, /never sensors/], [{ density: 1 }, /fixed/], [{ fixed: false }, /fixed/],
  ] as [Any, RegExp][]) assert.throws(() => world.addHeightfield({ ...field(), ...bad }), pattern, JSON.stringify(bad));
  assert.throws(() => world.addHeightfield(null as Any), TypeError);
  assert.equal(world.bodies.length, 0, 'nothing was added');
  assert.equal(world.solver.hasGeometry, false, 'nothing was compiled');
  const hf = world.addHeightfield({ ...field(), position: [1, 2, 3] })!;
  // Its body sits at its box's centre: (0, yc, 0) in its own frame
  const heights = field().heights;
  assert.deepEqual(hf.position, [1, 2 + (Math.min(...heights) + Math.max(...heights)) / 2, 3]);
  assert.throws(() => hf.moveTo([0, 0, 0]), /heightfields are immovable/);
  for (const state of [{ position: [0, 0, 0] }, { rotation: [0, 0, 0, 1] }, { velocity: [0, 1, 0] }, { angularVelocity: [0, 0, 1] }] as BodyState[]) {
    assert.throws(() => hf.set(state), /Body.set: heightfields are immovable/, JSON.stringify(state));
    assert.throws(() => hf.reset(state), /Body.reset: heightfields are immovable/, JSON.stringify(state));
  }
  hf.set({ velocity: [0, 0, 0] });
  assert.throws(() => hf.setFixed(false), /fixed/);
  assert.throws(() => hf.setSensor(true), /never sensors/);
  world.step();
  assert.throws(() => world.solver.setCollisionBackend(backend), /static meshes/);
  await assert.rejects(world.enableSdfCollisions(), /heightfields/);
  world.destroy();

  const other = await World.create({ device: fakeDevice(8).device, maxBodies: 16 });
  other.solver.setCollisionBackend(backend);
  assert.throws(() => other.addHeightfield(field()), /collision backend/);
  assert.equal(other.capabilities.heightfields, false);
  other.destroy();

  const sensing = await World.create({ device: fakeDevice(8).device, maxBodies: 16 });
  sensing.addSphere({ radius: 0.2, sensor: true });
  sensing.step();
  assert.throws(() => sensing.addHeightfield(field()), /sensors/);
  sensing.destroy();
});

test('no dynamic shape warns that it passes through heightfields (WC-8: boxes and hulls collide); a promoted f32 heightfield warns once', async () => {
  const warned: string[] = [];
  const warn = console.warn;
  console.warn = (m: string) => warned.push(m);
  try {
    const world = await World.create({ device: fakeDevice(8).device, maxBodies: 16 });
    world.addSphere({ radius: 0.2, position: [0, 1, 0] });
    world.addHeightfield(field());
    world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 2, 0] });
    world.addCapsule({ radius: 0.1, halfLength: 0.3, position: [1, 2, 0] });
    world.addBox({ size: [1, 1, 1], position: [5, 0, 0], fixed: true });
    // (Until the box and hull slice of WC-8 a dynamic box or hull passed through and was warned of once)
    assert.equal(warned.length, 0, warned.join('\n'));
    // A box first, then heightfields: no pass-through warning; the f32 promotion once
    const second = await World.create({ device: fakeDevice(9).device, maxBodies: 16 });
    second.addBox({ size: [0.5, 0.5, 0.5], position: [0, 2, 0] });
    second.addHull({ points: [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4], position: [1, 2, 0] });
    second.addHeightfield(field());
    second.addHeightfield({ ...field(), heights: field().heights.map((h) => 100 * h) });
    second.addHeightfield({ ...field(), heights: field().heights.map((h) => 100 * h) });
    assert.equal(warned.filter((m) => m.includes('pass through')).length, 0, warned.join('\n'));
    assert.equal(warned.filter((m) => m.includes('stored as f32')).length, 1, warned.join('\n'));
    world.destroy();
    second.destroy();
  } finally {
    console.warn = warn;
  }
});

test('boxes and hulls (WC-8): a heightfield compiles their geometryContacts variant as a mesh does, in either order, with no layout added', async () => {
  const warn = console.warn;
  console.warn = () => {};
  const layouts = (log: string[]) => log.filter((l) => l.startsWith('layout ') && !l.startsWith('layout undefined ')).length;
  const geometryModules = (modules: string[]) => modules.filter((code) => code.includes('fn geometryContacts('));
  // 2026-12-04 (STE-3730): the solid heightfields variant by default (layout.ts SOLID_HEIGHTFIELDS); `solidHeightfields:
  // false` compiles the modules of before, as this test pinned them then
  try {
    for (const solid of [false, true]) {
      const expected = (...args: Parameters<typeof makeGeometryContactsWGSL>) => solidHeightfieldsWGSL(makeGeometryContactsWGSL(...args), solid);
      const opt = solid ? {} : { solidHeightfields: false };
      // A dynamic box, then a heightfield: the box and heightfield variant; a later mesh compiles no geometry module
      const f = fakeDevice(8);
      const world = await World.create({ device: f.device, maxBodies: 32, ...opt });
      world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 2, 0] });
      world.step();
      let before = f.modules.length;
      world.addHeightfield(field());
      world.step();
      assert.deepEqual(geometryModules(f.modules.slice(before)), [expected(false, true, true, false)]);
      before = f.modules.length;
      world.addStaticMesh(floor(), { position: [0, 5, 0] });
      world.step();
      assert.deepEqual(geometryModules(f.modules.slice(before)), [], 'a mesh after a heightfield changes nothing');
      world.destroy();
      // A heightfield, then a dynamic box and a native hull: each remakes geometryContacts only, on the same layout
      const g = fakeDevice(9);
      const other = await World.create({ device: g.device, maxBodies: 32, ...opt });
      other.addHeightfield(field());
      other.step();
      assert.ok(!g.modules.some((code) => code.includes('fn polyContacts(')), 'no box variant before a box');
      const layoutsBefore = layouts(g.log);
      before = g.modules.length;
      other.addBox({ size: [0.5, 0.5, 0.5], position: [0, 2, 0] });
      other.step();
      assert.deepEqual(geometryModules(g.modules.slice(before)), [expected(false, true, true, false)]);
      before = g.modules.length;
      other.addHull({ points: [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4], position: [1, 2, 0] });
      other.step();
      assert.deepEqual(geometryModules(g.modules.slice(before)), [expected(false, true, true, true)]);
      assert.equal(layouts(g.log), layoutsBefore, 'no layout added');
      other.destroy();
    }
  } finally {
    console.warn = warn;
  }
});

test('with capsules, geometryContacts is the capsule and heightfield variant in either order; capsules warn for neither', async () => {
  const warned: string[] = [];
  const warn = console.warn;
  console.warn = (m: string) => warned.push(m);
  try {
    // 2026-12-04 (STE-3730): the solid heightfields variant by default (layout.ts SOLID_HEIGHTFIELDS); `solidHeightfields:
    // false` compiles the module of before, as this test pinned it then
    for (const solid of [false, true]) {
      const opt = solid ? {} : { solidHeightfields: false };
      const capsuleHeightfield = solidHeightfieldsWGSL(makeGeometryContactsWGSL(true, true), solid);
      // Capsules and a mesh first, then a heightfield
      const f = fakeDevice(8);
      const world = await World.create({ device: f.device, maxBodies: 32, ...opt });
      world.addCapsule({ radius: 0.1, halfLength: 0.3, position: [0, 1, 0] });
      world.addStaticMesh(floor());
      world.step();
      assert.ok(f.modules.includes(makeGeometryContactsWGSL(true)));
      const before = f.modules.length;
      world.addHeightfield({ ...field(), position: [0, -3, 0] });
      assert.deepEqual(f.modules.slice(before), [capsuleHeightfield]);
      world.step();
      world.destroy();
      // A heightfield first, then a capsule
      const h = fakeDevice(8);
      const other = await World.create({ device: h.device, maxBodies: 32, ...opt });
      other.addHeightfield(field());
      other.step();
      const n = h.modules.length;
      other.addCapsule({ radius: 0.1, halfLength: 0.3, position: [0, 3, 0] });
      assert.ok(h.modules.slice(n).includes(capsuleHeightfield));
      other.step();
      other.destroy();
    }
    // (Capsules collide with heightfields since WC-8's capsule slice: neither World warns)
    assert.equal(warned.filter((m) => m.includes('addHeightfield: only')).length, 0, warned.join('\n'));
    assert.ok(!warned.some((m) => m.includes('addStaticMesh: only')), warned.join('\n'));
  } finally {
    console.warn = warn;
  }
});

test('capsules against heightfields change only geometryContacts\' capsule and heightfield variant (the other three pinned from main at a53f888)', () => {
  // SHA-256 of makeGeometryContactsWGSL(capsules, heightfields) on origin/main at a53f888, computed on a checkout of it.
  // The capsule variant re-recorded 2026-12-04 (STE-3343), "capsule mesh query uses the capsule's own turned box,
  // lead-authorised"; the old value, which the old capsule text still reproduces:
  // '1bdb18720fdf0a8a3508a62a2393997946f4366fb14ce93eaff76f615ee0204a'
  const MAIN: [boolean, boolean, string][] = [
    [false, false, '695ce559a7739e2de015ee141c361c21426e2556d40eaebe035be2938e09dfb7'],
    [true, false, '96e565987b9bd5f081d60a25c11150091482c3f6ebd14dadd761cd5ae3cab1df'],
    [false, true, '5d9bebc36dca9cc688c2199290764914e440f7f592f5317e8b8546de15512922'],
  ];
  for (const [capsules, heightfields, hash] of MAIN) assert.equal(sha(makeGeometryContactsWGSL(capsules, heightfields)), hash, `capsules ${capsules}, heightfields ${heightfields}`);
  const both = makeGeometryContactsWGSL(true, true);
  assert.ok(both.includes('fn capsuleContacts(') && both.includes('fn hfNextInBox('));
  // capsuleContacts admits heightfield records (as geometryContacts does for spheres): both kind checks name it
  assert.equal(both.split('geometry[h].x != MESH_KIND && geometry[h].x != HEIGHTFIELD_KIND').length - 1, 2);
});

test('boxes and hulls against heightfields change only geometryContacts\' box and hull variants with heightfields', () => {
  // polyContacts admits heightfield records only with heightfields; the variants without are WC-6's text (pinned through
  // tests/mesh-variant.test.ts and box-hull-mesh's module fingerprints)
  for (const capsules of [false, true]) {
    for (const [boxes, hulls] of [[true, false], [false, true], [true, true]]) {
      const plain = makeGeometryContactsWGSL(capsules, false, boxes, hulls);
      const hf = makeGeometryContactsWGSL(capsules, true, boxes, hulls);
      assert.ok(!plain.includes('HEIGHTFIELD_KIND') && plain.includes('fn polyContacts('));
      // spheres', capsules' (with capsules) and polyContacts' kind checks name heightfield records
      assert.equal(hf.split('geometry[h].x != MESH_KIND && geometry[h].x != HEIGHTFIELD_KIND').length - 1, capsules ? 3 : 2);
    }
  }
});
