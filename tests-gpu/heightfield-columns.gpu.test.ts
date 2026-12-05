// Heightfield columns (STE-3747, src/avbd3d/gpu/wgsl-heightfield-columns.ts; opt-in `solidHeightfields: 'columns'`): a
// shape's vertices (a capsule's segment ends) under a heightfield triangle that made no point take its face. The pose
// grid of scripts/heightfield-gaps.ts, cut down: a table's leg (a box 0.08 x 0.47 x 0.08) and a chair's leg (a capsule,
// radius 4 cm, half length 0.19), each alone and as a part of its table or chair (examples/compounds-scene.ts), at rest
// with no gravity, tilted 45°, 70° and 85° from upright, turned 0° and 37° about y, the deepest point of the leg's foot
// 0.15, 0.25 and 0.4 m under a flat heightfield of 0.5 m cells, the foot at 5 x 5 places in a cell; one step. A foot
// (the 2 cm at the leg's lower end) has a point when a contact's anchor on the body is there.
//
// Bounds, stated 2026-12-04 before the first run (lead-set, STE-3747):
//   - with 'columns': every partly buried leg (some of it over the surface) has a point at its foot, alone and as a
//     part; a wholly buried leg of a chair or table whose other parts are over the surface (paired through them) has one
//     too (the pour's 5923 and 7473);
//   - with `true` (the default) the same grid has partly buried feet without a point for every case, so the test sees
//     the gap it closes (59 and 106 of 1,862 on the full grid).
// A wholly buried part of a body wholly under the surface is not paired with the heightfield at all (its box is the
// heights' range) and is not covered: these are left out (docs/FINDINGS.md 2026-12-04 "Heightfield columns").

import assert from 'node:assert/strict';
import { KINDS, PILE } from '../examples/compounds-scene.ts';
import { CONTACT_WORDS, MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { type Body, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any
const SAMPLES = 129, CELL = 0.5, SIZE = (SAMPLES - 1) * CELL;
const qmul = (a: Quat, b: Quat): Quat => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const turn = (ax: Vec3, deg: number): Quat => {
  const t = (deg * Math.PI) / 360;
  return [ax[0] * Math.sin(t), ax[1] * Math.sin(t), ax[2] * Math.sin(t), Math.cos(t)];
};

/** The anchors on each body of every contact of the last step (the body's frame). */
async function anchorsByBody(world: World): Promise<Map<number, number[][]>> {
  const gpu = world.solver as Any;
  const { manifolds, contacts } = await world.solver.readCounters();
  const parity = 1 - gpu.storage.parity;
  const mu = new Uint32Array(await gpu.read(gpu.storage.manifoldBuffers[parity], manifolds * MANIFOLD_WORDS * 4));
  const cf = new Float32Array(await gpu.read(gpu.storage.contactBuffers[parity], contacts * CONTACT_WORDS * 4));
  const out = new Map<number, number[][]>();
  for (let m = 0; m < manifolds; m++) {
    const o = m * MANIFOLD_WORDS;
    for (const [self, side] of [[mu[o], 0], [mu[o + 1], 4]]) {
      const list = out.get(self) ?? [];
      for (let c = mu[o + 2]; c < mu[o + 2] + (mu[o + 3] & 15); c++) list.push([...cf.subarray(c * CONTACT_WORDS + side, c * CONTACT_WORDS + side + 3)]);
      out.set(self, list);
    }
  }
  return out;
}

type Leg = 'box' | 'capsule' | 'table' | 'chair';
/** Feet without a point: partly buried legs, and wholly buried ones paired through their body's other parts. */
async function grid(device: GPUDevice, leg: Leg, solid: true | 'columns') {
  const capsule = leg === 'capsule' || leg === 'chair';
  const half = capsule ? 0.19 : 0.235, r = 0.04;
  const world = await World.create({ device, maxBodies: 512, gravity: [0, 0, 0], solidHeightfields: solid, storage: { growth: 'adaptive', perBody: { pairs: 16, manifolds: 16, contacts: 64, staged: 16 } } });
  try {
    world.addHeightfield({ heights: new Float32Array(SAMPLES * SAMPLES), rows: SAMPLES, columns: SAMPLES, size: [SIZE, SIZE] });
    const legs: { body: Body; at: Vec3; rot: Quat; legAt: Vec3; legRot: Quat; buried: boolean }[] = [];
    let k = 0;
    for (const tilt of [45, 70, 85]) for (const D of [0.15, 0.25, 0.4]) for (const yaw of [0, 37]) for (const u of [0.1, 0.3, 0.5, 0.7, 0.9]) for (const v of [0.1, 0.3, 0.5, 0.7, 0.9]) {
      const legRot = qmul(turn([0, 1, 0], yaw), turn([1, 0, 0], tilt));
      // The leg's lowest and highest points about its centre (box corners; capsule ends less or more the radius)
      const ys = (capsule ? [-half, half].map((y) => [0, y, 0]) : [-1, 1].flatMap((y) => [[-0.04, y * half, -0.04], [0.04, y * half, -0.04], [-0.04, y * half, 0.04], [0.04, y * half, 0.04]])).map((p) => transform(vec3(), [0, 0, 0], legRot, p as never)[1]);
      const low = Math.min(...ys) - (capsule ? r : 0), high = Math.max(...ys) + (capsule ? r : 0);
      const foot = transform(vec3(), [0, 0, 0], legRot, [0, -half, 0]);
      const cx = (k % 22) * 2 - SIZE / 2 + 2 + u * CELL, cz = Math.floor(k / 22) * 2 - SIZE / 2 + 2 + v * CELL;
      k++;
      const legAt: Vec3 = [cx - foot[0], -D - low, cz - foot[2]];
      const buried = high - low < D;
      // A lone leg wholly under the surface is not paired with the heightfield (not covered): left out
      if (buried && (leg === 'box' || leg === 'capsule')) continue;
      let body: Body;
      if (leg === 'box') body = world.addBox({ size: [0.08, 0.47, 0.08], position: legAt, rotation: legRot, density: PILE.density })!;
      else if (leg === 'capsule') body = world.addCapsule({ radius: r, halfLength: half, position: legAt, rotation: legRot, density: PILE.density })!;
      else {
        // The table or chair placed so the leg part (table part 2, chair part 3) is at legAt, turned as legRot
        const parts = leg === 'table' ? KINDS.table : KINDS.chair;
        const own = parts[leg === 'table' ? 2 : 3].position!;
        const placed = (p: Vec3): Vec3 => transform(vec3(), legAt, legRot, [p[0] - own[0], p[1] - own[1], p[2] - own[2]]) as never;
        // Every part's highest point (its corners; a capsule's ends plus its radius): a compound wholly under the
        // surface is not paired (not covered), left out
        const top = Math.max(...parts.flatMap((part) => {
          const c = part.position!;
          if (part.shape === 'box') return [0, 1, 2, 3, 4, 5, 6, 7].map((b) => placed([c[0] + ((b & 1 ? 0.5 : -0.5) * part.size[0]), c[1] + ((b & 2 ? 0.5 : -0.5) * part.size[1]), c[2] + ((b & 4 ? 0.5 : -0.5) * part.size[2])])[1]);
          if (part.shape === 'capsule') return [-1, 1].map((y) => placed([c[0], c[1] + y * part.halfLength, c[2]])[1] + part.radius);
          return [placed(c)[1]];
        }));
        if (top < 0) continue;
        const off = transform(vec3(), [0, 0, 0], legRot, own as never);
        body = world.addCompound({ parts: [...parts], position: [legAt[0] - off[0], legAt[1] - off[1], legAt[2] - off[2]], rotation: legRot, density: PILE.density })!;
      }
      legs.push({ body, at: [...body.position] as Vec3, rot: [...body.rotation] as Quat, legAt, legRot, buried });
    }
    world.step();
    await world.read();
    const { overflow } = await world.solver.readCounters();
    assert.equal(overflow, 0, `${leg}, ${solid}: no overflow`);
    const anchors = await anchorsByBody(world);
    let partly = 0, wholly = 0, partlyMissing = 0, whollyMissing = 0;
    for (const { body, at, rot, legAt, legRot, buried } of legs) {
      const inv: Quat = [-legRot[0], -legRot[1], -legRot[2], legRot[3]];
      const found = (anchors.get(body.index) ?? []).some((a) => {
        const w = transform(vec3(), at, rot, a as never);
        const l = transform(vec3(), [0, 0, 0], inv, [w[0] - legAt[0], w[1] - legAt[1], w[2] - legAt[2]]);
        return Math.abs(l[0]) <= 0.05 && Math.abs(l[2]) <= 0.05 && l[1] < -half + 0.02;
      });
      if (buried) { wholly++; if (!found) whollyMissing++; } else { partly++; if (!found) partlyMissing++; }
    }
    return { partly, wholly, partlyMissing, whollyMissing };
  } finally {
    world.destroy();
  }
}

for (const leg of ['box', 'capsule', 'table', 'chair'] as const) {
  gpuTest(`heightfield columns: every partly buried ${leg === 'box' || leg === 'capsule' ? `${leg} leg` : `${leg}'s leg`} has a point at its foot${leg === 'table' || leg === 'chair' ? ', and so does a wholly buried one paired through the rest of it' : ''}; the default misses some`, async (device) => {
    const columns = await grid(device, leg, 'columns');
    const solid = await grid(device, leg, true);
    assert.ok(columns.partly >= 100, `${leg}: ${columns.partly} partly buried legs`);
    assert.equal(columns.partlyMissing, 0, `${leg}, 'columns': ${columns.partlyMissing} of ${columns.partly} partly buried feet without a point`);
    assert.equal(columns.whollyMissing, 0, `${leg}, 'columns': ${columns.whollyMissing} of ${columns.wholly} wholly buried feet (paired through the body) without a point`);
    if (leg === 'table' || leg === 'chair') assert.ok(columns.wholly >= 10, `${leg}: ${columns.wholly} wholly buried legs`);
    assert.ok(solid.partlyMissing > 0, `${leg}, true: ${solid.partlyMissing} of ${solid.partly} partly buried feet without a point (the gap)`);
  });
}
