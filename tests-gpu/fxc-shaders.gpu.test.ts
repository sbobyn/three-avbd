// The hull shaders as FXC gets them (STE-4419, 2026-12-30; src/avbd3d/gpu/wgsl-fxc.ts), on the GPU at hand: the rewrite
// may change how a shader is compiled, never what it computes. Each scene is stepped with the shaders as written and
// with the rewritten ones, and every position and rotation must be equal bit for bit. Written before its first run.
//
// Read on Metal (M4 Max) and, where Dawn gives D3D12 to Node, on Windows, whose FXC cannot build the shaders as written:
// there only the rewritten ones run, and the test checks that they build and that nothing fell through the floor.

import assert from 'node:assert/strict';
import { World, type Body, type Vec3, type WorldOptions } from '../src/lib/index.ts';
import { usesFxc } from '../src/avbd3d/gpu/wgsl-fxc.ts';
import { device, gpuTest } from './device.ts';

const TETRA = [0, 0.5, 0, 0.4, -0.3, 0.3, -0.4, -0.3, 0.3, 0, -0.3, -0.45];
// Six sides and two ends: faces of more than four corners
const DRUM = [0, 1, 2, 3, 4, 5].flatMap((i) => [-0.25, 0.25].flatMap((y) => [0.4 * Math.cos(i * Math.PI / 3), y, 0.4 * Math.sin(i * Math.PI / 3)]));

/** Balls, boxes, tetrahedra and drums in layers, turned a little so that edges meet as well as faces. */
function heap(world: World, n: number): Body[] {
  return Array.from({ length: n }, (_, i) => {
    const position: Vec3 = [0.8 * ((i % 3) - 1) + 0.03 * (i % 7), 0.7 + 0.75 * Math.floor(i / 6), 0.8 * ((Math.floor(i / 3) % 2) - 0.5) + 0.02 * (i % 5)];
    const a = 0.35 * i, rotation: [number, number, number, number] = [Math.sin(a) * 0.6, 0, Math.sin(a) * 0.8, Math.cos(a)];
    if (i % 4 === 0) return world.addSphere({ radius: 0.3, position })!;
    if (i % 4 === 1) return world.addBox({ size: [0.6, 0.4, 0.5], position, rotation })!;
    return world.addHull({ points: i % 4 === 2 ? TETRA : DRUM, position, rotation })!;
  });
}
const compounds = (world: World, n: number): Body[] => Array.from({ length: n }, (_, i) => world.addCompound({
  parts: [{ shape: 'box', size: [1, 0.2, 0.4] }, { shape: 'hull', points: i % 2 ? TETRA : DRUM, position: [0.4, 0.4, 0] }, { shape: 'sphere', radius: 0.2, position: [-0.4, 0.25, 0] }],
  position: [0.5 * ((i % 2) - 0.5), 3.4 + 0.9 * i, 0.1 * i], rotation: [0, Math.sin(i), 0, Math.cos(i)],
})!);
const floor = (world: World): void => { world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true }); };

const scenes: Record<string, { options?: Partial<WorldOptions>; build(world: World): Body[] }> = {
  'a heap of balls, boxes and hulls': { build: (w) => { floor(w); return heap(w, 24); } },
  'the same without hullVertexContacts': { options: { hullVertexContacts: false }, build: (w) => { floor(w); return heap(w, 24); } },
  'the same with CCD': { options: { ccd: true }, build: (w) => { floor(w); return heap(w, 24); } },
  'the same in centimetres (units)': { options: { units: { length: 0.1 } }, build: (w) => { floor(w); return heap(w, 24); } },
  'compounds with hull and ball children on a heap, with CCD': { options: { ccd: true }, build: (w) => { floor(w); return [...heap(w, 12), ...compounds(w, 6)]; } },
  'the same on a heightfield': {
    build: (w) => { w.addHeightfield({ rows: 8, columns: 8, heights: Float32Array.from({ length: 64 }, (_, i) => 0.05 * (i % 3)), size: [16, 16] }); return [...heap(w, 12), ...compounds(w, 6)]; },
  },
};

/** The scene's end state after `steps`, and how many of its shader modules hold a hull helper as FXC gets it. */
async function run(name: string, fxc: boolean, steps: number): Promise<{ state: number[]; rewritten: number; low: number }> {
  const { options, build } = scenes[name];
  const platform = Object.getOwnPropertyDescriptor(process, 'platform')!;
  const make = device!.createShaderModule;
  let rewritten = 0;
  device!.createShaderModule = function (this: GPUDevice, d: GPUShaderModuleDescriptor) {
    if (d.code.includes('// clipHull, written out')) rewritten++;
    return make.call(this, d);
  };
  Object.defineProperty(process, 'platform', { ...platform, value: fxc ? 'win32' : 'darwin' });
  try {
    const world = await World.create({ device: device!, maxBodies: 64, requireHulls: true, ...options });
    const bodies = build(world);
    for (let i = 0; i < steps; i++) { world.step(); if (i % 10 === 9) await world.read(); }
    await world.read();
    const state = bodies.flatMap((b) => [...b.position, ...b.rotation]);
    const low = Math.min(...bodies.map((b) => b.position[1]));
    world.destroy();
    return { state, rewritten, low };
  } finally {
    Object.defineProperty(process, 'platform', platform);
    device!.createShaderModule = make;
  }
}

for (const name of Object.keys(scenes)) {
  gpuTest(`the shaders for FXC compute the same, bit for bit: ${name}`, async () => {
    const after = await run(name, true, 90);
    assert.ok(after.rewritten > 0, 'no module was rewritten');
    assert.ok(after.low > -0.1 && after.state.every(Number.isFinite), `lowest body at ${after.low}`);
    if (usesFxc(device!)) return; // the shaders as written do not build here
    const before = await run(name, false, 90);
    assert.equal(before.rewritten, 0);
    assert.deepEqual(after.state, before.state);
  });
}

gpuTest('control: a rewrite that did change a contact would be seen', async () => {
  // One plane fewer in the clipping moves the heap: the scenes do reach the lines rewritten
  const make = device!.createShaderModule;
  const as = await run('a heap of balls, boxes and hulls', true, 90);
  device!.createShaderModule = function (this: GPUDevice, d: GPUShaderModuleDescriptor) {
    return make.call(this, { ...d, code: d.code.replace('if (db <= PLANE_EPSILON && count < MAX_CLIP) { tmp[count] = b; count++; }', 'if (db <= PLANE_EPSILON && count < 3u) { tmp[count] = b; count++; }') });
  };
  try {
    const broken = await run('a heap of balls, boxes and hulls', true, 90);
    assert.notDeepEqual(broken.state, as.state);
  } finally {
    device!.createShaderModule = make;
  }
});
