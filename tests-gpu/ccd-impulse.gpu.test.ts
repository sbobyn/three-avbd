// A begin's impulse under CCD includes the speculative steps' pushes (STE-3732, src/lib/contacts.ts PENDING_WGSL): with
// `ccd` on, a pair's all-open (speculative) manifolds add their push to a pending set each step, and the begin adds the
// pair's pending push since its last closed step to its own step's. Before, a bullet's begin reported only its own
// step's push (0.84 of m·v at 50 m/s, 0.67 at 100, 0 at 200: docs/FINDINGS.md 2026-12-04 "CCD bullets", cause 1).
// Bounds were stated before this file's first run (after a scratch run of scripts/ccd-bullets.ts), at dt 1/60, 10
// iterations and the World's gravity:
//
// - A 10 cm box, a 5 cm sphere and a 10 cm hull cube, into a 2 cm fixed box wall and a static mesh wall: at density 1
//   at 50, 100 and 200 m/s, at density 1000 at 50 m/s, and dense spheres at 100 and 200 m/s. Each hit has exactly one
//   begin; its impulse is m·v within 2% at 50 and 100 m/s, and at 200 m/s at least 0.9 of m·v and at most 1.02 (the
//   stopping step's last 17 m/s ends with λ 0, so 0.085 of m·v is in no final λ).
// - Snapshots: saved between the speculative step and the begin (a 1 g box at 100 m/s), restored into a World that
//   never stepped, the begin's impulse is the uninterrupted run's exactly. The same snapshot without its contactPending
//   section (as one saved before STE-3732) loads, into that World and into one whose pending sets exist, with the
//   pending sets empty: the begin then reports its own step's push only (0.6-0.75 of m·v; it was 0.67-0.68).
//   Corrected after the first run, the scene, not a bound: it was a 1 kg box at 100 m/s, a shot the impact step spins
//   (cause 3; begin 1.102 of m·v, 0.772 without the pending push), not the 1 g shot the figures above are from.
//
// Not asserted (the report's numbers, M4 Max): dense boxes and hulls at 100-200 m/s either pass the wall or are spun
// by the impact step and thrown back (cause 3), so their begin is more than m·v (1.03-1.10) or a pass's.

import assert from 'node:assert/strict';
import { type Body, type ContactEvent, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

const R = 0.05, S = Math.SQRT1_2, DT = 1 / 60;
const CUBE: number[] = [];
for (let k = 0; k < 8; k++) CUBE.push(k & 1 ? R : -R, k & 2 ? R : -R, k & 4 ? R : -R);
type Kind = 'box' | 'sphere' | 'hull';

async function scene(device: GPUDevice, wall: 'box' | 'mesh', kind: Kind, speed: number, density: number) {
  const world = await World.create({ device, maxBodies: 8, ccd: true });
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
  if (wall === 'box') world.addBox({ size: [0.02, 4, 4], position: [0, 2, 0], fixed: true });
  else world.addStaticMesh(gridMesh(4, 4, 1), { position: [0, 2, 0], rotation: [0, 0, -S, S] as Quat });
  const common = { position: [2 + 0.5 * speed * DT, 2, 0] as Vec3, velocity: [-speed, 0, 0] as Vec3, density, reportContacts: true };
  const b: Body = kind === 'box' ? world.addBox({ size: [2 * R, 2 * R, 2 * R], ...common })! : kind === 'sphere' ? world.addSphere({ radius: R, ...common })! : world.addHull({ points: CUBE, ...common })!;
  const mv = density * (kind === 'sphere' ? (4 / 3) * Math.PI * R ** 3 : (2 * R) ** 3) * speed;
  const begins: ContactEvent[] = [];
  world.onContact((e) => { if (e.type === 'begin') begins.push(e); });
  return { world, b, mv, begins };
}

gpuTest('ccd impulse: a bullet\'s begin carries its speculative steps\' push (m·v within 2% at 50-100 m/s, at least 0.9 at 200)', async (device) => {
  const failed: string[] = [];
  const rows: string[] = [];
  const shots: [Kind, number, number][] = [];
  for (const kind of ['box', 'sphere', 'hull'] as Kind[]) for (const speed of [50, 100, 200]) shots.push([kind, speed, 1]);
  for (const kind of ['box', 'sphere', 'hull'] as Kind[]) shots.push([kind, 50, 1000]);
  shots.push(['sphere', 100, 1000], ['sphere', 200, 1000]);
  for (const wall of ['box', 'mesh'] as const) for (const [kind, speed, density] of shots) {
    const { world, b, mv, begins } = await scene(device, wall, kind, speed, density);
    try {
      let passed = false;
      for (let s = 0; s < 12; s++) {
        world.step();
        await world.read();
        if (b.position[0] < -0.01) passed = true;
      }
      const what = `${kind} at ${speed} m/s, density ${density}, ${wall} wall`;
      const ratio = begins.length ? begins[0].impulse / mv : Number.NaN;
      rows.push(`${kind}/${wall}/${density}/${speed} ${ratio.toFixed(3)}`);
      const ok = speed === 200 ? ratio >= 0.9 && ratio <= 1.02 : Math.abs(ratio - 1) <= 0.02;
      if (passed || begins.length !== 1 || !ok) failed.push(`${what}: passed ${passed}, ${begins.length} begins, impulse ${ratio} m·v`);
    } finally {
      world.destroy();
    }
  }
  console.log(`ccd impulse, begin over m·v: ${rows.join(', ')}`);
  assert.deepEqual(failed, []);
});

gpuTest('ccd impulse: a snapshot between the speculative step and the begin keeps the pending push; one without it loads empty', async (device) => {
  /** Steps `n`, reads, and returns the first begin's impulse over m·v, if any. */
  const run = async (s: Awaited<ReturnType<typeof scene>>, n: number) => {
    for (let k = 0; k < n; k++) s.world.step();
    await s.world.read();
    return s.begins.length ? s.begins[0].impulse / s.mv : Number.NaN;
  };
  const a = await scene(device, 'box', 'box', 100, 1);
  const b = await scene(device, 'box', 'box', 100, 1);
  const c = await scene(device, 'box', 'box', 100, 1);
  try {
    // Speculative at step 2, closed (the begin) at step 3 (scripts/ccd-bullets.ts)
    assert.ok(Number.isNaN(await run(a, 2)), 'no begin before the closing step');
    const snapshot = await a.world.save();
    assert.ok(snapshot.sections.contactPending, 'the pending sets are saved once made');
    const whole = await run(a, 4);
    assert.equal(a.begins.length, 1);

    await b.world.restore(snapshot);
    assert.equal(await run(b, 4), whole, 'restored into a World that never stepped');

    // As saved before STE-3732: no contactPending section
    const old = { ...snapshot, header: { ...snapshot.header, sections: snapshot.header.sections.filter((e) => e.name !== 'contactPending') }, sections: { ...snapshot.sections } };
    delete old.sections.contactPending;
    await b.world.restore(old);
    b.begins.length = 0;
    const fresh = await run(b, 4);
    await run(c, 6);
    await c.world.restore(old);
    c.begins.length = 0;
    const stepped = await run(c, 4);
    console.log(`ccd impulse snapshot: begin ${whole.toFixed(4)} of m·v; from a snapshot without pending sets ${fresh.toFixed(4)} (into a World that had them ${stepped.toFixed(4)})`);
    for (const r of [fresh, stepped]) assert.ok(r >= 0.6 && r <= 0.75, `without the pending push ${r}`);
    assert.equal(stepped, fresh);
    assert.ok(Math.abs(whole - 1) <= 0.02, `with it ${whole}`);
  } finally {
    a.world.destroy();
    b.world.destroy();
    c.world.destroy();
  }
});
