// Opt-in deep-contact recovery on the GPU (STE-3739, src/avbd3d/gpu/wgsl-deep-contacts.ts, World `deepContacts`; the
// reference's Solver.deepAlpha, deepDepth and depenetrationSpeed). Bounds stated before the first run:
//   - seeded single step against the reference with the same opt-in (the pattern of avbd3d-gpu.gpu.test.ts's parity
//     test): boxes found 2-30 cm into a fixed box, every pose within 1e-5 of the reference's (that test's bound); the
//     GPU without the opt-in is further than that from it (the comparison sees the change);
//   - through World, a box, a capsule and a chair (a compound) found 0.2 m into a heightfield, a static mesh and a
//     fixed box at rest: the first step's correction is the reference's formula, 0.05 m at (1 - 0.99) and the 0.14 m
//     past it at (1 - 0.9), 14.5 mm, within 0.05 mm, where the default corrects 1.9 mm; a box found 0.4 m in leaves no
//     faster than the 1 m/s cap (plus 1e-3); one found 4 cm in (within `depth`) moves as without the option, within
//     1e-6 m over 60 steps;
//   - (2026-12-04, after the row was rewritten without a branch) a setting that does not act steps bit for bit as the
//     default: that 4 cm box (its lowest point each step), and the released chair pile (scene 6) over 360 frames with
//     { alpha: 0.9, depth: 10, speed: 1000 } (every body float). With a branch over the row the pile's floats moved,
//     753 of 1120, though no contact was changed (docs/FINDINGS.md 2026-12-04 "`deepContacts` as a default").
// Why the default recovers 1% a step: docs/FINDINGS.md 2026-12-04 "A deep contact recovers 1% a step".

import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { KINDS } from '../examples/compounds-scene.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { type Body, World } from '../src/lib/index.ts';
import { measuredFrame } from '../src/sdf-released/metrics.ts';
import { instantiateReleased, loadReleasedScene, type ReadAsset } from '../src/sdf-released/scenes.ts';
import { gpuTest } from './device.ts';

const DEEP = { alpha: 0.9, depth: 0.05, speed: 1 };

/** A reference with four boxes found 2, 10, 20 and 30 cm into a fixed box (z up), after `frames` steps with the opt-in. */
function sunkRef(frames: number): Solver {
  const s = new Solver();
  Object.assign(s, { deepAlpha: DEEP.alpha, deepDepth: DEEP.depth, depenetrationSpeed: DEEP.speed });
  new Rigid(s, [20, 20, 1], 0, 0.5, [0, 0, -0.5]);
  [0.02, 0.1, 0.2, 0.3].forEach((depth, i) => new Rigid(s, [0.4, 0.4, 0.4], 1, 0.5, [2 * i - 3, 0, 0.2 - depth]));
  for (let f = 0; f < frames; f++) s.step();
  return s;
}

gpuTest('seeded single step matches the reference with the same opt-in', async (device) => {
  for (const frames of [0, 5, 20]) {
    const diffs: number[] = [];
    for (const deep of [true, false]) {
      const ref = sunkRef(frames);
      const gpu = new GpuSolver3D(device, ref, { spatialSort: false, ...(deep ? { deepContacts: DEEP } : {}) });
      gpu.params.matchNearest = false;
      gpu.params.faceBias = false;
      gpu.params.reuseContacts = false;
      gpu.params.startAtRest = false;
      gpu.params.massPenalty = false;
      gpu.seedFrom(ref);
      gpu.fixedColors = gpu.sequentialColors();
      gpu.step();
      ref.step();
      const bodies = await gpu.readBodies();
      let d = 0;
      ref.bodies.forEach((body, i) => {
        for (let k = 0; k < 3; k++) d = Math.max(d, Math.abs(bodies[i * BODY_FLOATS + k] - body.positionLin[k]));
        for (let k = 0; k < 4; k++) d = Math.max(d, Math.abs(bodies[i * BODY_FLOATS + 4 + k] - body.positionAng[k]));
      });
      diffs.push(d);
      gpu.destroy();
    }
    console.log(`frame ${frames}: pose diff from the reference with the opt-in ${diffs[0].toExponential(2)}; the GPU without it ${diffs[1].toExponential(2)}`);
    assert.ok(diffs[0] < 1e-5, `frame ${frames}: pose diff ${diffs[0]}`);
    assert.ok(diffs[1] > 1e-5, `frame ${frames}: without the opt-in only ${diffs[1]} from it`);
  }
});

type Floor = 'heightfield' | 'mesh' | 'box';
type Shape = 'box' | 'capsule' | 'chair';

/** The lowest points of a body: box corners, capsule and compound part bottoms. */
function lowest(body: Body, shape: Shape): number {
  if (shape === 'box') return Math.min(...Array.from({ length: 8 }, (_, k) => transform(vec3(), body.position, body.rotation, [k & 1 ? 0.2 : -0.2, k & 2 ? 0.2 : -0.2, k & 4 ? 0.2 : -0.2])[1]));
  if (shape === 'capsule') return Math.min(...[-1, 1].map((s) => transform(vec3(), body.position, body.rotation, [0, s * 0.19, 0])[1] - 0.04));
  let low = Infinity;
  for (const c of body.compound!.shape.children) {
    const [x, y, z] = c.size;
    if (c.shape === 'box') {
      for (let k = 0; k < 8; k++) low = Math.min(low, transform(vec3(), body.position, body.rotation, transform(vec3(), c.position, c.rotation, [(k & 1 ? 0.5 : -0.5) * x, (k & 2 ? 0.5 : -0.5) * y, (k & 4 ? 0.5 : -0.5) * z]))[1]);
      continue;
    }
    const r = x / 2, h = Math.max(y / 2 - r, 0);
    for (const s of [-1, 1]) low = Math.min(low, transform(vec3(), body.position, body.rotation, transform(vec3(), c.position, c.rotation, [0, s * h, 0]))[1] - r);
  }
  return low;
}

/** One body found `depth` under a flat floor at y = 0, at rest: its lowest point each step and its fastest rise. */
async function sunk(device: GPUDevice, floor: Floor, shape: Shape, depth: number, deep: boolean, steps: number) {
  const make = async (lift: number) => {
    const world = await World.create({ device, maxBodies: 4, ...(deep ? { deepContacts: DEEP } : {}) });
    if (floor === 'heightfield') world.addHeightfield({ heights: new Float32Array(17 * 17), rows: 17, columns: 17, size: [8, 8] });
    else if (floor === 'box') world.addBox({ size: [8, 1, 8], position: [0, -0.5, 0], fixed: true });
    else {
      const positions: number[] = [], indices: number[] = [];
      for (let i = 0; i <= 16; i++) for (let j = 0; j <= 16; j++) positions.push((j / 16 - 0.5) * 8, 0, (i / 16 - 0.5) * 8);
      for (let i = 0; i < 16; i++) for (let j = 0; j < 16; j++) {
        const a = i * 17 + j;
        indices.push(a, a + 17, a + 1, a + 1, a + 17, a + 18);
      }
      world.addStaticMesh({ positions, indices });
    }
    const o = { position: [0, 1 + lift, 0] as [number, number, number], density: 500 };
    const body = shape === 'box' ? world.addBox({ size: [0.4, 0.4, 0.4], ...o })! : shape === 'capsule' ? world.addCapsule({ radius: 0.04, halfLength: 0.19, ...o })! : world.addCompound({ parts: [...KINDS.chair], ...o })!;
    return { world, body };
  };
  const probe = await make(0);
  const lift = -depth - lowest(probe.body, shape);
  probe.world.destroy();
  const { world, body } = await make(lift);
  try {
    const low = [lowest(body, shape)];
    let rise = 0;
    for (let k = 0; k < steps; k++) {
      world.step();
      await world.read();
      low.push(lowest(body, shape));
      rise = Math.max(rise, body.velocity[1]);
    }
    return { low, rise };
  } finally {
    world.destroy();
  }
}

gpuTest('a body found 0.2 m deep is corrected by the formula on a heightfield, a mesh and a box; the cap holds; a shallow one is unchanged', async (device) => {
  // The first step's correction: 0.05 m at 1% and the 0.14 m past it (beyond the 1 cm margin) at 10%
  const formula = DEEP.depth * 0.01 + (0.2 - 0.01 - DEEP.depth) * (1 - DEEP.alpha);
  for (const floor of ['heightfield', 'mesh', 'box'] as Floor[]) {
    for (const shape of ['box', 'capsule', 'chair'] as Shape[]) {
      const on = await sunk(device, floor, shape, 0.2, true, 10);
      const off = await sunk(device, floor, shape, 0.2, false, 10);
      const first = on.low[1] - on.low[0], firstOff = off.low[1] - off.low[0];
      console.log(`${shape} on a ${floor}, 0.2 m in: first step ${(1000 * first).toFixed(2)} mm (formula ${(1000 * formula).toFixed(2)}; default ${(1000 * firstOff).toFixed(2)}), ${(1000 * -on.low[10]).toFixed(1)} mm in after 10 (default ${(1000 * -off.low[10]).toFixed(1)}), fastest rise ${on.rise.toFixed(3)} m/s`);
      assert.ok(Math.abs(first - formula) < 5e-5, `${shape} on a ${floor}: first step ${first} m, formula ${formula}`);
    }
  }
  const capped = await sunk(device, 'heightfield', 'box', 0.4, true, 30);
  console.log(`box 0.4 m in: fastest rise ${capped.rise.toFixed(4)} m/s (cap 1), ${(1000 * -capped.low[30]).toFixed(1)} mm in after 30 steps`);
  assert.ok(capped.rise <= DEEP.speed + 1e-3, `rose at ${capped.rise} m/s`);
  const [shallowOn, shallowOff] = [await sunk(device, 'heightfield', 'box', 0.04, true, 60), await sunk(device, 'heightfield', 'box', 0.04, false, 60)];
  const apart = Math.max(...shallowOn.low.map((y, k) => Math.abs(y - shallowOff.low[k])));
  console.log(`box 4 cm in: with and without the option apart by at most ${apart.toExponential(2)} m over 60 steps`);
  assert.ok(apart <= 1e-6, `shallow box ${apart} m apart`);
  const moved = shallowOn.low.filter((y, k) => !Object.is(y, shallowOff.low[k])).length;
  assert.equal(moved, 0, `shallow box: ${moved} of ${shallowOn.low.length} steps not bit for bit the default's`);
});

gpuTest('a setting that never acts steps the released chair pile bit for bit as the default', async (device) => {
  const read: ReadAsset = async (path) => {
    const b = await readFile(new URL(`../tests/fixtures/${path}`, import.meta.url));
    return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
  };
  const run = async (deep: boolean) => {
    const scene = await loadReleasedScene(6, read);
    const { world, bodies } = await instantiateReleased(scene, { device, ...(deep ? { deepContacts: { alpha: 0.9, depth: 10, speed: 1000 } } : {}) });
    try {
      for (let frame = 1; frame <= 360; frame++) await measuredFrame(scene, world, bodies, frame, false);
      return await world.solver.readBodies();
    } finally {
      world.destroy();
      scene.dispose();
    }
  };
  const [on, off] = [await run(true), await run(false)];
  const differ = on.filter((x, i) => !Object.is(x, off[i])).length;
  console.log(`released chair pile, 360 frames: ${differ} of ${on.length} body floats differ from the default`);
  assert.equal(differ, 0);
});
